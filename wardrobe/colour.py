"""Colour characteristics: dominant colour via k-means in CIELAB, plus a harmony score."""
from __future__ import annotations

import numpy as np
from PIL import Image
from skimage.color import lab2rgb, rgb2hsv, rgb2lab
from sklearn.cluster import KMeans

from .config import KMEANS_K, SEED

# Hue difference (degrees) -> harmony. Same/analogous hues and complements work,
# ~60-90 degrees tends to clash. A transparent, hand-set rule used by the baseline.
_HUE_X = [0, 30, 60, 90, 120, 150, 180]
_HUE_Y = [1.0, 0.9, 0.5, 0.35, 0.6, 0.75, 0.85]


def is_neutral(sat: float, val: float) -> bool:
    """Black, white, grey (low saturation) and very dark colours go with anything."""
    return sat < 0.18 or val < 0.20


def describe(img: Image.Image, k: int = KMEANS_K) -> dict:
    """Dominant-colour descriptor of the garment (white studio background ignored)."""
    arr = np.asarray(img.convert("RGB").resize((64, 64)), dtype=np.float64) / 255.0
    lab = rgb2lab(arr).reshape(-1, 3)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    px = lab[~((lab[:, 0] > 92) & (chroma < 8))]
    if len(px) < 50:
        px = lab
    k_eff = max(1, min(k, len(np.unique(px.round(1), axis=0))))
    km = KMeans(n_clusters=k_eff, n_init=5, random_state=SEED).fit(px)
    counts = np.bincount(km.labels_, minlength=k_eff)
    main = km.cluster_centers_[int(np.argmax(counts))]
    rgb = lab2rgb(main.reshape(1, 1, 3)).reshape(3)
    h, s, v = rgb2hsv(rgb.reshape(1, 1, 3)).reshape(3)
    return {"lab": main.tolist(), "rgb": [int(round(c * 255)) for c in rgb],
            "hue": float(h * 360), "sat": float(s), "val": float(v),
            "neutral": bool(is_neutral(s, v))}


def harmony(c1: dict, c2: dict) -> float:
    if c1["neutral"] and c2["neutral"]:
        return 1.0
    if c1["neutral"] or c2["neutral"]:
        return 0.9
    d = abs(c1["hue"] - c2["hue"])
    d = min(d, 360 - d)
    return float(np.interp(d, _HUE_X, _HUE_Y))


def colour_pair_features(c1: dict, c2: dict) -> list[float]:
    d = abs(c1["hue"] - c2["hue"])
    d = min(d, 360 - d)
    return [harmony(c1, c2), d / 180.0, abs(c1["lab"][0] - c2["lab"][0]) / 100.0,
            abs(c1["sat"] - c2["sat"]), float(c1["neutral"] and c2["neutral"]),
            float(c1["neutral"] != c2["neutral"])]
