"""Metrics: Precision@K, Recall@K, NDCG@K (per wardrobe ranking) and Outfit Compatibility Accuracy."""
from __future__ import annotations

import numpy as np

from .config import TOP_K


def precision_at_k(rel, k=TOP_K):
    return float(np.sum(rel[:k]) / k)


def recall_at_k(rel, total_rel, k=TOP_K):
    return float(np.sum(rel[:k]) / total_rel) if total_rel else np.nan


def ndcg_at_k(rel, k=TOP_K):
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(np.asarray(rel[:k]) * disc[:len(rel[:k])]))
    ideal = np.sort(rel)[::-1][:k]
    idcg = float(np.sum(ideal * disc[:len(ideal)]))
    return dcg / idcg if idcg > 0 else np.nan


def evaluate_wardrobe(scorer, outfits, labels, k=TOP_K) -> dict:
    """Rank this wardrobe's labelled outfits by score; relevant = labelled compatible."""
    y = np.asarray(labels)
    s = scorer.score_outfits(outfits)
    rel = y[np.argsort(-s, kind="stable")]
    return {"P@3": precision_at_k(rel, k), "R@3": recall_at_k(rel, int(y.sum()), k),
            "NDCG@3": ndcg_at_k(rel, k),
            "OCA": float(np.mean((s >= scorer.threshold) == (y == 1)))}
