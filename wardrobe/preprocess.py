"""Image preprocessing: remove corrupted files, resize to 224x224."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import IMG_SIZE


def _open(src):
    return Image.open(io.BytesIO(src)) if isinstance(src, (bytes, bytearray)) else Image.open(src)


def load_clean_image(src) -> Image.Image:
    """Open a path or raw bytes as RGB. Raises ValueError for corrupted/unreadable files."""
    try:
        _open(src).verify()          # detects truncated / corrupt files
        img = _open(src)
        img.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError(f"Unreadable or corrupted image: {exc}") from exc
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
    img = img.convert("RGB")
    if min(img.size) < 32:
        raise ValueError("Image is too small (minimum 32 px on each side).")
    return img


def to_model_input(imgs: list[Image.Image], size: int = IMG_SIZE) -> np.ndarray:
    """Resize to size x size (aspect ratio kept, white padding). Returns float32 in 0-255.
    Model-specific normalisation is applied inside FeatureExtractor."""
    out = [np.asarray(ImageOps.pad(im, (size, size), color=(255, 255, 255)), dtype=np.float32)
           for im in imgs]
    return np.stack(out)
