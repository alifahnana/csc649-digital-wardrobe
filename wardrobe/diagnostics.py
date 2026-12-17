"""Diagnostics for 'why is performance near chance?'  All splits are by wardrobe.

1. Label statistics and chance levels.
2. Ranking quality as ROC-AUC (threshold-free), with bootstrap CI over wardrobes.
3. Does the colour-harmony rule agree with the labels at all?
4. Learning curve: does more training data help?
5. Label-permutation test: what does 'no signal' look like in this exact setup?
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from .config import BACKBONES, RESULTS_DIR, SEED, WARDROBE_DIR
from .dataset import load_labelled_outfits
from .features import FeatureExtractor
from .scoring import BaselineScorer, HybridScorer


def oof_scores(outfits, make, k, train_fraction=1.0, rng=None):
    """Out-of-fold scores: each outfit is scored by a model that never saw its wardrobe."""
    groups = np.array([o["wardrobe"] for o in outfits])
    scores = np.full(len(outfits), np.nan)
    for tr, te in GroupKFold(n_splits=k).split(outfits, groups=groups):
        if train_fraction < 1.0:
            wards = sorted(set(groups[tr]))
            keep = set(rng.choice(wards, size=max(2, math.ceil(train_fraction * len(wards))), replace=False))
            tr = [i for i in tr if groups[i] in keep]
        scorer = make().fit([outfits[i]["items"] for i in tr], [outfits[i]["label"] for i in tr])
        scores[te] = scorer.score_outfits([outfits[i]["items"] for i in te])
    return scores


def within_auc(outfits, scores) -> pd.Series:
    """ROC-AUC computed inside each wardrobe (what ranking within a wardrobe needs)."""
    res = {}
    for w in sorted({o["wardrobe"] for o in outfits}):
        idx = [i for i, o in enumerate(outfits) if o["wardrobe"] == w]
        y = [outfits[i]["label"] for i in idx]
        if len(set(y)) == 2:
            res[w] = roc_auc_score(y, scores[idx])
    return pd.Series(res, dtype=float)


def boot_ci(vals, rng, n=2000):
    vals = np.asarray(vals)
    means = [rng.choice(vals, len(vals)).mean() for _ in range(n)]
    return np.percentile(means, [2.5, 97.5])


def permute_within_wardrobe(outfits, rng):
    new = [dict(o) for o in outfits]
    for w in {o["wardrobe"] for o in new}:
        idx = [i for i, o in enumerate(new) if o["wardrobe"] == w]
        labs = [new[i]["label"] for i in idx]
        rng.shuffle(labs)
        for i, l in zip(idx, labs):
            new[i]["label"] = l
    return new


def run(labels_csv, backbones=BACKBONES, extractor_factory=FeatureExtractor, n_splits=5, n_perm=30,
        out_dir=RESULTS_DIR, wardrobe_root=WARDROBE_DIR):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    primary = "mobilenetv2" if "mobilenetv2" in backbones else backbones[0]
    auc_rows, prim = [], None

    for bi, bb in enumerate(backbones):
        outfits = load_labelled_outfits(labels_csv, extractor_factory(bb), wardrobe_root)
        k = min(n_splits, len({o["wardrobe"] for o in outfits}))
        y = np.array([o["label"] for o in outfits])
        if bi == 0:
            per_w = pd.Series(y).groupby([o["wardrobe"] for o in outfits]).mean()
            p = y.mean()
            print("== 1. Label statistics ==")
            print(f"outfits: {len(y)}, wardrobes: {len(per_w)}, compatible: {p:.1%}")
            print(f"positive rate per wardrobe: min {per_w.min():.2f}, max {per_w.max():.2f}, std {per_w.std():.2f}")
            print(f"chance levels: accuracy of always predicting the majority = {max(p, 1 - p):.3f}; "
                  f"expected Precision@3 of random ranking = {p:.3f}; AUC of random ranking = 0.5")
            base = BaselineScorer().score_outfits([o["items"] for o in outfits])
            rho, pv = spearmanr(base, y)
            print("\n== 3. Does colour harmony agree with your labels? ==")
            print(f"mean harmony, compatible outfits: {base[y == 1].mean():.3f}; incompatible: {base[y == 0].mean():.3f}")
            print(f"Spearman correlation harmony vs label: {rho:.3f} (p = {pv:.3f})")
            sc = oof_scores(outfits, BaselineScorer, k)
            aw = within_auc(outfits, sc)
            lo, hi = boot_ci(aw, rng)
            auc_rows.append({"method": "baseline", "within_wardrobe_auc": aw.mean(), "ci_low": lo, "ci_high": hi,
                             "pooled_auc": roc_auc_score(y, sc), "wardrobes": len(aw)})
            base_outfits = outfits
        sc = oof_scores(outfits, HybridScorer, k)
        aw = within_auc(outfits, sc)
        lo, hi = boot_ci(aw, rng)
        auc_rows.append({"method": bb, "within_wardrobe_auc": aw.mean(), "ci_low": lo, "ci_high": hi,
                         "pooled_auc": roc_auc_score(y, sc), "wardrobes": len(aw)})
        if bb == primary:
            prim = (outfits, k, aw.mean())

    auc = pd.DataFrame(auc_rows).round(3); auc.to_csv(out / "diagnostics_auc.csv", index=False)
    print("\n== 2. Ranking quality (AUC; 0.5 = chance), 95% bootstrap CI over wardrobes ==")
    print(auc.to_string(index=False))

    outfits, k, obs = prim
    lc = []
    for f in (0.25, 0.5, 0.75, 1.0):
        for rep in range(1 if f == 1.0 else 3):
            sc = oof_scores(outfits, HybridScorer, k, f, rng)
            lc.append({"train_fraction": f, "auc": within_auc(outfits, sc).mean()})
    lc = pd.DataFrame(lc).groupby("train_fraction").auc.agg(["mean", "std"]).reset_index().round(3)
    lc.to_csv(out / "diagnostics_learning_curve.csv", index=False)
    print(f"\n== 4. Learning curve ({primary}): within-wardrobe AUC vs share of training wardrobes ==")
    print(lc.to_string(index=False))

    nulls = {}
    for name, make in (("baseline", BaselineScorer), (primary, HybridScorer)):
        real = auc[auc.method == name].within_wardrobe_auc.iloc[0]
        dist = []
        for _ in range(n_perm):
            perm = permute_within_wardrobe(outfits, rng)
            dist.append(within_auc(perm, oof_scores(perm, make, k)).mean())
        nulls[name] = (real, np.array(dist))
    pd.DataFrame({n: d for n, (_, d) in nulls.items()}).to_csv(out / "diagnostics_permutation.csv", index=False)
    print(f"\n== 5. Label-permutation test ({n_perm} shuffles within each wardrobe) ==")
    for n, (real, d) in nulls.items():
        pval = (1 + np.sum(d >= real)) / (1 + len(d))
        print(f"{n}: real AUC {real:.3f}; shuffled-label AUC {d.mean():.3f} +/- {d.std():.3f}; permutation p = {pval:.3f}")

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].bar(auc.method, auc.within_wardrobe_auc,
              yerr=[auc.within_wardrobe_auc - auc.ci_low, auc.ci_high - auc.within_wardrobe_auc], capsize=3)
    ax[0].axhline(0.5, color="r", ls="--", label="chance"); ax[0].set_ylim(0.3, 0.9)
    ax[0].set_title("AUC within wardrobe (95% CI)"); ax[0].tick_params(axis="x", rotation=30); ax[0].legend()
    ax[1].errorbar(lc.train_fraction, lc["mean"], yerr=lc["std"].fillna(0), marker="o")
    ax[1].axhline(0.5, color="r", ls="--"); ax[1].set_xlabel("share of training wardrobes")
    ax[1].set_ylabel("AUC"); ax[1].set_title(f"Learning curve ({primary})")
    real, d = nulls[primary]
    ax[2].hist(d, bins=12, alpha=.7, label="shuffled labels"); ax[2].axvline(real, color="k", label="real labels")
    ax[2].set_title(f"Permutation test ({primary})"); ax[2].set_xlabel("AUC"); ax[2].legend()
    fig.tight_layout(); (out / "plots").mkdir(exist_ok=True)
    fig.savefig(out / "plots" / "diagnostics.png", dpi=200); plt.close(fig)
    print(f"\nSaved tables and plots/diagnostics.png in {out}")
