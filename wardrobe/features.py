"""Frozen pretrained CNNs used as feature extractors (transfer learning).

The ImageNet classification head is removed and global average pooling gives one
embedding per image: 1280-d (MobileNetV2, EfficientNet-B0) or 2048-d (ResNet50).
All three share the same pipeline so the comparison is fair.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .config import BACKBONES, DEFAULT_BACKBONE, IMG_SIZE
from .preprocess import to_model_input


class FeatureExtractor:
    def __init__(self, backbone: str = DEFAULT_BACKBONE):
        if backbone not in BACKBONES:
            raise ValueError(f"Unknown backbone '{backbone}'. Choose from {BACKBONES}.")
        self.backbone = backbone
        self._model = None
        self._pre = None

    def _build(self):
        if self._model is not None:
            return
        from tensorflow.keras import applications as apps  # lazy: keeps the rest TF-free
        kw = dict(include_top=False, weights="imagenet", pooling="avg",
                  input_shape=(IMG_SIZE, IMG_SIZE, 3))
        if self.backbone == "mobilenetv2":
            self._model, self._pre = apps.MobileNetV2(**kw), apps.mobilenet_v2.preprocess_input
        elif self.backbone == "resnet50":
            self._model, self._pre = apps.ResNet50(**kw), apps.resnet50.preprocess_input
        else:
            self._model, self._pre = apps.EfficientNetB0(**kw), apps.efficientnet.preprocess_input
        self._model.trainable = False

    @property
    def n_params(self) -> int:
        self._build()
        return int(self._model.count_params())

    @property
    def device(self) -> str:
        import tensorflow as tf
        return "GPU" if tf.config.list_physical_devices("GPU") else "CPU"

    def embed(self, imgs: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        self._build()
        x = to_model_input(imgs)
        chunks = [self._model.predict(self._pre(x[i:i + batch_size].copy()), verbose=0)
                  for i in range(0, len(x), batch_size)]
        return np.vstack(chunks).astype(np.float32)
