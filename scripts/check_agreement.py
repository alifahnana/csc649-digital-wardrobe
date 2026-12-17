"""Inter-annotator agreement between two label files, on the outfits both have labelled.

python scripts/check_agreement.py data/labels/labels_hanie.csv data/agreement/agree_sara.csv

Tip: keep the second person's partial file OUTSIDE data/labels, or name it so it does not start with
'labels_', otherwise merge_labels.py would shrink your dataset to the overlapping outfits."""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

if len(sys.argv) != 3:
    sys.exit(__doc__)
KEY = ["wardrobe", "top", "bottom", "shoes"]
da = pd.read_csv(sys.argv[1], dtype=str)[KEY + ["label"]].rename(columns={"label": "a"})
db = pd.read_csv(sys.argv[2], dtype=str)[KEY + ["label"]].rename(columns={"label": "b"})
m = da.merge(db, on=KEY).dropna()
m = m[m.a.isin(["0", "1"]) & m.b.isin(["0", "1"])]
a, b = m.a.astype(int).to_numpy(), m.b.astype(int).to_numpy()
if len(m) < 20:
    sys.exit(f"Only {len(m)} outfits labelled by both. Need at least ~50 for a meaningful kappa.")
kappa = cohen_kappa_score(a, b)
rng = np.random.default_rng(0)
boots = []
for _ in range(2000):
    i = rng.integers(0, len(m), len(m))
    if len(set(a[i])) > 1 or len(set(b[i])) > 1:
        boots.append(cohen_kappa_score(a[i], b[i]))
lo, hi = np.percentile(boots, [2.5, 97.5])
label = ("poor" if kappa < 0 else "slight" if kappa <= 0.2 else "fair" if kappa <= 0.4 else
         "moderate" if kappa <= 0.6 else "substantial" if kappa <= 0.8 else "almost perfect")
print(f"outfits labelled by both: {len(m)}")
print(f"raw agreement: {np.mean(a == b):.1%}   (random agreement would be about {np.mean(a)*np.mean(b)+(1-np.mean(a))*(1-np.mean(b)):.1%})")
print(f"Cohen's kappa: {kappa:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  -> {label} (Landis & Koch scale)")
print(f"share labelled compatible: annotator A {a.mean():.1%}, annotator B {b.mean():.1%}")
print("confusion matrix (rows = A, columns = B; order 0, 1):")
print(confusion_matrix(a, b, labels=[0, 1]))
