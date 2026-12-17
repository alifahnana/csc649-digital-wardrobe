"""Are most wardrobe items 'neutral' (so the colour-harmony rule scores almost every pair ~1.0)?
python scripts/check_colours.py"""
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wardrobe.colour import describe, harmony  # noqa: E402
from wardrobe.config import WARDROBE_DIR  # noqa: E402

items = {}
for p in sorted(WARDROBE_DIR.glob("*/*/*.jpg")):
    items[p] = (p.parent.parent.name, p.parent.name, describe(Image.open(p).convert("RGB")))
if not items:
    sys.exit("No images found in data/wardrobes.")
d = [v[2] for v in items.values()]
print(f"items: {len(d)}")
print(f"flagged neutral (low saturation or very dark): {np.mean([c['neutral'] for c in d]):.1%}")
print(f"saturation < 0.18: {np.mean([c['sat'] < 0.18 for c in d]):.1%}; value < 0.20 (near black): {np.mean([c['val'] < 0.2 for c in d]):.1%}")
for cat in ("top", "bottom", "shoes"):
    sub = [v[2] for v in items.values() if v[1] == cat]
    print(f"  {cat:7s} neutral: {np.mean([c['neutral'] for c in sub]):.1%}")
rng = random.Random(0)
by = {}
for w, c, col in items.values():
    by.setdefault((w, c), []).append(col)
h = []
for w in {k[0] for k in by}:
    for t in by.get((w, "top"), []):
        for b in by.get((w, "bottom"), []):
            h.append(harmony(t, b))
h = np.array(h)
print(f"top-bottom pairs: {len(h)}; harmony >= 0.9 for {np.mean(h >= 0.9):.1%}; below 0.6 for {np.mean(h < 0.6):.1%}")
print("If most pairs score >= 0.9, the colour rule cannot separate good from bad outfits (ceiling effect).")
