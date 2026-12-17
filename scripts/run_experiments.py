"""python scripts/run_experiments.py [--folds 5] [--backbones mobilenetv2 resnet50 efficientnetb0]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wardrobe.config import BACKBONES, LABEL_DIR  # noqa: E402
from wardrobe.experiments import run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=BACKBONES)
a = ap.parse_args()
run(LABEL_DIR / "labels_final.csv", backbones=a.backbones, n_splits=a.folds)
