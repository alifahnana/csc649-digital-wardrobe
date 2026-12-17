"""python scripts/run_diagnostics.py [--folds 5] [--n-perm 30]
Run after merge_labels.py (and ideally after run_experiments.py so embeddings are cached)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wardrobe.config import BACKBONES, LABEL_DIR  # noqa: E402
from wardrobe.diagnostics import run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--n-perm", type=int, default=30)
ap.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=BACKBONES)
a = ap.parse_args()
run(LABEL_DIR / "labels_final.csv", backbones=a.backbones, n_splits=a.folds, n_perm=a.n_perm)
