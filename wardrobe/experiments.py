"""Experiments: baseline vs backbones, ablation, configuration sensitivity, efficiency, qualitative.
Everything is split by wardrobe (GroupKFold)."""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold

from .config import BACKBONES, MODEL_DIR, RESULTS_DIR, WARDROBE_DIR
from .dataset import load_labelled_outfits
from .evaluate import evaluate_wardrobe
from .features import FeatureExtractor
from .plots import make_plots, qualitative
from .preprocess import load_clean_image
from .scoring import BaselineScorer, HybridScorer
from .storage import Wardrobe

METRICS = ["P@3", "R@3", "NDCG@3", "OCA"]
ABLATIONS = {                       # name -> feature groups used by the logistic regression
    "colour_only": ("colour", "pair"),
    "embedding_only": ("emb", "pair"),
    "emb+colour": ("emb", "colour"),            # no pair-type indicator
    "full": ("emb", "colour", "pair"),
}
PCA_GRID = (8, 16, 32, 64)
C_GRID = (0.01, 0.1, 1.0, 10.0)


def _cv(outfits, make, name, k, rows):
    groups = [o["wardrobe"] for o in outfits]
    for tr, te in GroupKFold(n_splits=k).split(outfits, groups=groups):
        train, test = [outfits[i] for i in tr], [outfits[i] for i in te]
        scorer = make().fit([o["items"] for o in train], [o["label"] for o in train])
        for w in sorted({o["wardrobe"] for o in test}):
            sub = [o for o in test if o["wardrobe"] == w]
            m = evaluate_wardrobe(scorer, [o["items"] for o in sub], [o["label"] for o in sub])
            rows.append({"method": name, "wardrobe": w, **m})


def _efficiency(ext, outfits, bb, n=32, reps=3):
    paths = sorted({it["path"] for o in outfits for it in o["items"]})[:n]
    imgs = [load_clean_image(p) for p in paths]
    ext.embed(imgs[:4])                                   # warm-up
    t = time.perf_counter()
    for _ in range(reps):
        ext.embed(imgs)
    ms = (time.perf_counter() - t) / (reps * len(imgs)) * 1000
    params = getattr(ext, "n_params", 0)
    return {"method": bb, "embedding_dim": int(outfits[0]["items"][0]["emb"].shape[0]),
            "params_M": round(params / 1e6, 2), "size_MB_fp32": round(params * 4 / 1e6, 1),
            "ms_per_image": round(ms, 2), "device": getattr(ext, "device", "n/a")}


def _summary(df, path):
    s = df.groupby("method", sort=False)[METRICS].agg(["mean", "std"]).round(3)
    s.to_csv(path)
    return s


def run(labels_csv, backbones=BACKBONES, extractor_factory=FeatureExtractor, n_splits=5,
        out_dir=RESULTS_DIR, save_models=True, wardrobe_root=WARDROBE_DIR) -> pd.DataFrame:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows, abl, sens, eff = [], [], [], []
    primary = "mobilenetv2" if "mobilenetv2" in backbones else backbones[0]
    for bi, bb in enumerate(backbones):
        ext = extractor_factory(bb)
        outfits = load_labelled_outfits(labels_csv, ext, wardrobe_root)
        names = sorted({o["wardrobe"] for o in outfits})
        k = min(n_splits, len(names))
        print(f"[{bb}] {len(outfits)} labelled outfits, {len(names)} wardrobes, {k} folds")
        if bi == 0:
            _cv(outfits, BaselineScorer, "baseline", k, rows)
        _cv(outfits, HybridScorer, bb, k, rows)
        eff.append(_efficiency(ext, outfits, bb))
        if bb == primary:
            _cv(outfits, BaselineScorer, "baseline", k, abl)
            for name, feats in ABLATIONS.items():
                _cv(outfits, lambda f=feats: HybridScorer(features=f), name, k, abl)
            for n in PCA_GRID:
                _cv(outfits, lambda n=n: HybridScorer(n_components=n), f"pca={n}", k, sens)
            for c in C_GRID:
                _cv(outfits, lambda c=c: HybridScorer(C=c), f"C={c:g}", k, sens)
            held = names[0]                              # qualitative: model never saw this wardrobe
            rest = [o for o in outfits if o["wardrobe"] != held]
            m = HybridScorer().fit([o["items"] for o in rest], [o["label"] for o in rest])
            (out_dir / "plots").mkdir(exist_ok=True)
            qualitative(Wardrobe(held, wardrobe_root).load_items(ext), m,
                        out_dir / "plots" / "qualitative.png", f"{bb}, held-out wardrobe {held}")
        if save_models:
            MODEL_DIR.mkdir(exist_ok=True)
            joblib.dump(HybridScorer().fit([o["items"] for o in outfits], [o["label"] for o in outfits]),
                        MODEL_DIR / f"{bb}_hybrid.joblib")

    per = pd.DataFrame(rows); per.to_csv(out_dir / "per_wardrobe.csv", index=False)
    pd.DataFrame(abl).to_csv(out_dir / "ablation.csv", index=False)
    pd.DataFrame(sens).to_csv(out_dir / "sensitivity.csv", index=False)
    pd.DataFrame(eff).to_csv(out_dir / "efficiency.csv", index=False)
    print("\n== Main comparison ==");  print(_summary(per, out_dir / "summary.csv").to_string())
    print("\n== Ablation ==");         print(_summary(pd.DataFrame(abl), out_dir / "ablation_summary.csv").to_string())
    print("\n== Sensitivity ==");      print(_summary(pd.DataFrame(sens), out_dir / "sensitivity_summary.csv").to_string())
    print("\n== Efficiency ==");       print(pd.DataFrame(eff).to_string(index=False))

    base = per[per.method == "baseline"].set_index("wardrobe"); tests = []
    for m in [x for x in per.method.unique() if x != "baseline"]:
        cur = per[per.method == m].set_index("wardrobe")
        for metric in ["P@3", "NDCG@3", "OCA"]:
            d = (cur[metric] - base[metric]).dropna()
            try:
                p = float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0
            except ValueError:
                p = float("nan")
            tests.append({"method": m, "metric": metric, "mean_diff_vs_baseline": round(d.mean(), 3),
                          "wilcoxon_p": round(p, 4)})
    pd.DataFrame(tests).to_csv(out_dir / "significance_vs_baseline.csv", index=False)
    print("\n== Significance vs baseline =="); print(pd.DataFrame(tests).to_string(index=False))
    make_plots(out_dir)
    print(f"\nTables and plots written to {out_dir}")
    return per
