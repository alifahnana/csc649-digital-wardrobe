"""Figures for the report, generated from the CSVs written by experiments.run()."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import RESULTS_DIR
from .recommend import recommend

METRICS = ["P@3", "R@3", "NDCG@3", "OCA"]


def _bars(ax, df, metric, title):
    g = df.groupby("method", sort=False)[metric].agg(["mean", "std"]).fillna(0)
    ax.bar(g.index, g["mean"], yerr=g["std"], capsize=3)
    ax.set_title(title); ax.set_ylim(0, 1.05); ax.tick_params(axis="x", rotation=30)


def make_plots(out_dir=RESULTS_DIR) -> None:
    out = Path(out_dir); fig_dir = out / "plots"; fig_dir.mkdir(exist_ok=True)

    per = pd.read_csv(out / "per_wardrobe.csv")           # 1. main comparison
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, m in zip(axes, METRICS):
        _bars(ax, per, m, m)
    fig.suptitle("Baseline vs backbones (mean and std across test wardrobes)")
    fig.tight_layout(); fig.savefig(fig_dir / "main_comparison.png", dpi=200); plt.close(fig)

    if (out / "ablation.csv").exists():                   # 2. ablation
        ab = pd.read_csv(out / "ablation.csv")
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        for ax, m in zip(axes, ["P@3", "NDCG@3", "OCA"]):
            _bars(ax, ab, m, m)
        fig.suptitle("Ablation: which feature groups matter?")
        fig.tight_layout(); fig.savefig(fig_dir / "ablation.png", dpi=200); plt.close(fig)

    if (out / "sensitivity.csv").exists():                # 3. configuration sensitivity
        se = pd.read_csv(out / "sensitivity.csv")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, key in zip(axes, ["pca", "C"]):
            sub = se[se.method.str.startswith(key + "=")].copy()
            sub["v"] = sub.method.str.split("=").str[1].astype(float)
            g = sub.groupby("v")[["NDCG@3", "OCA"]].mean().sort_index()
            g.plot(ax=ax, marker="o", logx=(key == "C"))
            ax.set_xlabel("PCA components" if key == "pca" else "regularisation C (log scale)")
            ax.set_ylim(0, 1.05)
        fig.suptitle("Sensitivity to configuration")
        fig.tight_layout(); fig.savefig(fig_dir / "sensitivity.png", dpi=200); plt.close(fig)

    if (out / "efficiency.csv").exists():                 # 4. accuracy vs cost
        ef = pd.read_csv(out / "efficiency.csv")
        mean = per.groupby("method")["NDCG@3"].mean()
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for _, r in ef.iterrows():
            ax.scatter(r.ms_per_image, mean[r.method], s=60)
            ax.annotate(f"{r.method}\n{r.size_MB_fp32:.0f} MB", (r.ms_per_image, mean[r.method]),
                        textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax.set_xlabel("embedding time (ms per image)"); ax.set_ylabel("NDCG@3")
        ax.set_title("Accuracy vs computational cost")
        fig.tight_layout(); fig.savefig(fig_dir / "efficiency.png", dpi=200); plt.close(fig)


def qualitative(items, scorer, path, title="", n=3) -> None:
    """Top-n and bottom-n ranked outfits for one wardrobe (qualitative error analysis)."""
    total = sum(i["category"] == "top" for i in items) * sum(i["category"] == "bottom" for i in items) \
        * sum(i["category"] == "shoes" for i in items)
    recs = recommend(items, scorer, total)
    rows = [("Best", r) for r in recs[:n]] + [("Worst", r) for r in recs[-n:]]
    fig, axes = plt.subplots(len(rows), 3, figsize=(6, 2.1 * len(rows)))
    for (tag, r), ax_row in zip(rows, axes):
        for ax, it in zip(ax_row, r["items"]):
            ax.imshow(plt.imread(it["path"])); ax.axis("off")
        ax_row[0].set_title(f"{tag}: score {r['score']:.2f}", fontsize=8, loc="left")
    fig.suptitle(title, fontsize=9); fig.tight_layout()
    fig.savefig(path, dpi=150); plt.close(fig)
