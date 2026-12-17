"""Sample candidate outfits per wardrobe for manual labelling.

python scripts/make_label_sheets.py --per-wardrobe 30
Each annotator copies data/labels/candidates.csv to data/labels/labels_<name>.csv, fills the
'label' column (1 = compatible, 0 = not) using the preview images, then run merge_labels.py.
Guideline to agree on beforehand: label 1 if you would happily wear the three items together.
"""
import argparse
import itertools
import random
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wardrobe.config import LABEL_DIR, SEED, WARDROBE_DIR  # noqa: E402
from wardrobe.storage import Wardrobe  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--per-wardrobe", type=int, default=30)
a = ap.parse_args()

rng = random.Random(SEED)
prev = LABEL_DIR / "previews"; prev.mkdir(parents=True, exist_ok=True)
rows = []
for wdir in sorted(p for p in WARDROBE_DIR.iterdir() if p.is_dir()):
    items = Wardrobe(wdir.name).list_items()
    by = {c: [i for i in items if i["category"] == c] for c in ("top", "bottom", "shoes")}
    combos = list(itertools.product(by["top"], by["bottom"], by["shoes"]))
    for n, (t, b, s) in enumerate(rng.sample(combos, min(a.per_wardrobe, len(combos)))):
        sheet = Image.new("RGB", (3 * 224, 224), "white")
        for x, it in enumerate((t, b, s)):
            im = Image.open(it["path"]).convert("RGB"); im.thumbnail((224, 224))
            sheet.paste(im, (x * 224, 0))
        fn = f"{wdir.name}_{n:03d}.jpg"; sheet.save(prev / fn)
        rows.append({"wardrobe": wdir.name, "top": t["id"], "bottom": b["id"],
                     "shoes": s["id"], "preview": fn, "label": ""})
pd.DataFrame(rows).to_csv(LABEL_DIR / "candidates.csv", index=False)
print(f"{len(rows)} candidate outfits -> {LABEL_DIR / 'candidates.csv'}")
