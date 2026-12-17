"""Load labelled outfits (labels_final.csv) together with item embeddings and colours."""
from __future__ import annotations

import pandas as pd

from .config import WARDROBE_DIR
from .storage import Wardrobe


def load_labelled_outfits(labels_csv, extractor, root=WARDROBE_DIR) -> list[dict]:
    df = pd.read_csv(labels_csv, dtype=str)
    outfits = []
    for name, g in df.groupby("wardrobe"):
        items = {(it["category"], it["id"]): it for it in Wardrobe(name, root).load_items(extractor)}
        for r in g.itertuples():
            try:
                trio = (items[("top", r.top)], items[("bottom", r.bottom)], items[("shoes", r.shoes)])
            except KeyError:
                print(f"[skip] missing item in {name}: {r.top}/{r.bottom}/{r.shoes}")
                continue
            outfits.append({"wardrobe": name, "items": trio, "label": int(r.label)})
    return outfits
