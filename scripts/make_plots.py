"""Regenerate figures from results/*.csv without re-running experiments."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from wardrobe.plots import make_plots  # noqa: E402

make_plots()
