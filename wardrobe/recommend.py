"""Enumerate top x bottom x shoes combinations from the wardrobe, rank, and explain."""
from __future__ import annotations

import numpy as np

from .colour import harmony
from .config import PAIR_NAMES
from .scoring import cosine


def _by_category(items):
    return ([i for i in items if i["category"] == c] for c in ("top", "bottom", "shoes"))


def recommend(items, scorer, top_n: int = 5) -> list[dict]:
    tops, bottoms, shoes = _by_category(items)
    if not (tops and bottoms and shoes):
        raise ValueError("Add at least one top, one bottom and one pair of shoes.")
    TB = scorer.pair_matrix(tops, bottoms, 0)
    BS = scorer.pair_matrix(bottoms, shoes, 1)
    TS = scorer.pair_matrix(tops, shoes, 2)
    S = (TB[:, :, None] + BS[None, :, :] + TS[:, None, :]) / 3.0      # (T, B, S)
    order = np.argsort(-S, axis=None)[:top_n]
    out = []
    for flat in order:
        i, j, k = np.unravel_index(flat, S.shape)
        t, b, s = tops[i], bottoms[j], shoes[k]
        pairs = []
        for name, x, y, sc in zip(PAIR_NAMES, (t, b, t), (b, s, s), (TB[i, j], BS[j, k], TS[i, k])):
            pairs.append({"pair": name, "score": float(sc),
                          "colour_harmony": harmony(x["colour"], y["colour"]),
                          "visual_similarity": cosine(x["emb"], y["emb"]) if "emb" in x else None})
        out.append({"items": (t, b, s), "score": float(S[i, j, k]), "pairs": pairs,
                    "why": explain(pairs)})
    return out


def explain(pairs: list[dict]) -> list[str]:
    h = float(np.mean([p["colour_harmony"] for p in pairs]))
    lines = []
    if h >= 0.85:
        lines.append(f"Colours work well together (average harmony {h:.2f}): neutral or close hues.")
    elif h >= 0.6:
        lines.append(f"Colours are acceptable together (average harmony {h:.2f}).")
    else:
        lines.append(f"Colours may clash (average harmony {h:.2f}); other signals lifted this outfit.")
    best, worst = max(pairs, key=lambda p: p["score"]), min(pairs, key=lambda p: p["score"])
    lines.append(f"Strongest match: {best['pair']} ({best['score']:.2f}).")
    if worst is not best:
        lines.append(f"Weakest match: {worst['pair']} ({worst['score']:.2f}).")
    return lines
