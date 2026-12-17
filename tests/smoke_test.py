"""End-to-end check with synthetic garments and a fake extractor (no TensorFlow needed).
python tests/smoke_test.py"""
import colorsys
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import wardrobe.dataset as ds  # noqa: E402
import wardrobe.experiments as ex  # noqa: E402
import wardrobe.storage as st  # noqa: E402
from wardrobe.colour import describe, harmony  # noqa: E402
from wardrobe.preprocess import load_clean_image  # noqa: E402
from wardrobe.recommend import recommend  # noqa: E402
from wardrobe.scoring import BaselineScorer  # noqa: E402


class FakeExtractor:
    n_params = 0
    def __init__(self, backbone): self.backbone = backbone
    def embed(self, imgs):
        out = []
        for im in imgs:
            m = np.asarray(im.resize((8, 8)), dtype=np.float32).reshape(-1)[:192] / 255
            out.append(np.r_[m, np.random.RandomState(int(m.sum() * 1000) % 2**31).randn(64)])
        return np.array(out, dtype=np.float32)


tmp = Path(tempfile.mkdtemp())
rng = random.Random(0)
def garment(path):
    h, s, v = rng.random(), rng.choice([0.05, 0.8]), rng.uniform(0.4, 1)
    c = tuple(int(x * 255) for x in colorsys.hsv_to_rgb(h, s, v))
    im = Image.new("RGB", (120, 160), "white"); im.paste(Image.new("RGB", (80, 120), c), (20, 20)); im.save(path)

# corrupted file must be rejected
bad = tmp / "bad.jpg"; bad.write_bytes(b"not an image")
try: load_clean_image(str(bad)); raise SystemExit("corrupt image accepted")
except ValueError: pass

root = tmp / "wardrobes"
for w in range(8):
    wd = st.Wardrobe(f"w{w}", root)
    for c, n in (("top", 5), ("bottom", 4), ("shoes", 3)):
        for i in range(n): garment(wd.dir / c / f"{c}{i}.jpg")
rows = []
for w in range(8):
    items = st.Wardrobe(f"w{w}", root).list_items()
    cols = {i["id"]: describe(Image.open(i["path"])) for i in items}
    by = {c: [i["id"] for i in items if i["category"] == c] for c in ("top", "bottom", "shoes")}
    for _ in range(30):
        t, b, s = rng.choice(by["top"]), rng.choice(by["bottom"]), rng.choice(by["shoes"])
        h = np.mean([harmony(cols[t], cols[b]), harmony(cols[b], cols[s]), harmony(cols[t], cols[s])])
        rows.append({"wardrobe": f"w{w}", "top": t, "bottom": b, "shoes": s, "label": int(h > 0.8)})
labels = tmp / "labels_final.csv"; pd.DataFrame(rows).to_csv(labels, index=False)
print("positive rate:", np.mean([r["label"] for r in rows]).round(2))

per = ex.run(labels, backbones=("mobilenetv2", "resnet50"), extractor_factory=FakeExtractor,
             n_splits=4, out_dir=tmp / "results", save_models=False, wardrobe_root=root)
for f in ["summary.csv", "ablation.csv", "sensitivity.csv", "efficiency.csv", "significance_vs_baseline.csv",
          "plots/main_comparison.png", "plots/ablation.png", "plots/sensitivity.png",
          "plots/efficiency.png", "plots/qualitative.png"]:
    assert (tmp / "results" / f).exists(), f

# recommendation + explanation
items = st.Wardrobe("w0", root).load_items(FakeExtractor("mobilenetv2"))
recs = recommend(items, BaselineScorer(), 3)
print(recs[0]["score"], recs[0]["why"])
assert len(recs) == 3 and recs[0]["score"] >= recs[1]["score"] >= recs[2]["score"]
print("SMOKE TEST OK")
