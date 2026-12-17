"""A wardrobe is a folder: data/wardrobes/<name>/<category>/<item_id>.jpg.
The folder an image sits in IS its manually assigned category."""
from __future__ import annotations

import re
import shutil
import uuid
from pathlib import Path

import numpy as np

from .colour import describe
from .config import CATEGORIES, WARDROBE_DIR
from .preprocess import load_clean_image

_EXT = {".jpg", ".jpeg", ".png", ".webp"}


class Wardrobe:
    def __init__(self, name: str, root: Path = WARDROBE_DIR):
        self.name = re.sub(r"[^A-Za-z0-9_-]", "_", name.strip()) or "wardrobe"
        self.dir = Path(root) / self.name
        for c in CATEGORIES:
            (self.dir / c).mkdir(parents=True, exist_ok=True)

    def add_item(self, src, category: str) -> str:
        if category not in CATEGORIES:
            raise ValueError(f"Category must be one of {CATEGORIES}.")
        img = load_clean_image(src)          # rejects corrupted files
        item_id = uuid.uuid4().hex[:10]
        img.save(self.dir / category / f"{item_id}.jpg", quality=95)
        return item_id

    def remove_item(self, item_id: str) -> None:
        for c in CATEGORIES:
            for p in (self.dir / c).glob(f"{item_id}.*"):
                p.unlink()
        shutil.rmtree(self.dir / ".cache", ignore_errors=True)

    def list_items(self) -> list[dict]:
        return [{"id": p.stem, "category": c, "path": str(p)}
                for c in CATEGORIES
                for p in sorted((self.dir / c).iterdir()) if p.suffix.lower() in _EXT]

    def load_items(self, extractor) -> list[dict]:
        """Items with embedding ('emb') and colour descriptor ('colour'). Embeddings are cached on disk."""
        items, todo = [], []
        for it in self.list_items():
            try:
                it["_img"] = load_clean_image(it["path"])
            except ValueError:
                continue                      # skip corrupted files
            cache = self.dir / ".cache" / extractor.backbone / f"{it['category']}_{it['id']}.npy"
            it["_cache"] = cache
            if cache.exists():
                it["emb"] = np.load(cache)
            else:
                todo.append(it)
            items.append(it)
        if todo:
            embs = extractor.embed([it["_img"] for it in todo])
            for it, e in zip(todo, embs):
                it["_cache"].parent.mkdir(parents=True, exist_ok=True)
                np.save(it["_cache"], e)
                it["emb"] = e
        for it in items:
            it["colour"] = describe(it["_img"])
            del it["_img"], it["_cache"]
        return items
