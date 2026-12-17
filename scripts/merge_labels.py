"""Merge annotator files (data/labels/labels_<name>.csv): report Cohen's kappa, majority vote."""
import sys
from functools import reduce
from itertools import combinations
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wardrobe.config import LABEL_DIR  # noqa: E402

KEY = ["wardrobe", "top", "bottom", "shoes"]
files = [f for f in sorted(LABEL_DIR.glob("labels_*.csv")) if f.stem != "labels_final"]
if not files:
    sys.exit("No annotator files found (labels_<name>.csv in data/labels).")
if len(files) == 1:
    print("WARNING: only one annotator, so no inter-annotator agreement (kappa) can be reported.")
frames = []
for f in files:
    d = pd.read_csv(f, dtype=str)[KEY + ["label"]]
    frames.append(d.rename(columns={"label": f.stem.replace("labels_", "")}))
m = reduce(lambda x, y: x.merge(y, on=KEY), frames).dropna()
names = [c for c in m.columns if c not in KEY]
m[names] = m[names].astype(int)
for x, y in combinations(names, 2):
    print(f"Cohen's kappa {x} vs {y}: {cohen_kappa_score(m[x], m[y]):.3f}")
votes = m[names].sum(axis=1)
m = m[votes * 2 != len(names)].copy()            # drop ties
m["label"] = (votes[m.index] * 2 > len(names)).astype(int)
m[KEY + ["label"]].to_csv(LABEL_DIR / "labels_final.csv", index=False)
print(f"{len(m)} outfits kept ({m.label.mean():.0%} compatible) -> labels_final.csv")