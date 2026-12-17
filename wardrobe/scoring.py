"""Compatibility scoring.

BaselineScorer : category rules + colour harmony only (the proposal's baseline).
HybridScorer   : visual embedding + colour + category pair-type -> logistic regression.

Outfit score = mean of the three pair scores (top-bottom, bottom-shoes, top-shoes).
Category rules are enforced by construction: an outfit is exactly one top, one bottom, one shoes.
Training uses weak supervision: an outfit's label is given to each of its three pairs.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .colour import colour_pair_features, harmony
from .config import PAIRS, PCA_COMPONENTS, SEED

# scikit-learn >= 1.10 warns that C will be renamed alpha (alpha = 1/C). Behaviour is unchanged.
warnings.filterwarnings("ignore", category=FutureWarning, message=".*'C' was deprecated.*")


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


class BaseScorer:
    name = "base"
    threshold = 0.5

    def score_pairs(self, pairs, pair_idx: int) -> np.ndarray:
        raise NotImplementedError

    def pair_matrix(self, A, B, pair_idx: int) -> np.ndarray:
        s = self.score_pairs([(a, b) for a in A for b in B], pair_idx)
        return s.reshape(len(A), len(B))

    def score_outfits(self, outfits) -> np.ndarray:
        """outfits: list of (top, bottom, shoes) item dicts."""
        if not outfits:
            return np.array([])
        tb = self.score_pairs([(t, b) for t, b, _ in outfits], 0)
        bs = self.score_pairs([(b, s) for _, b, s in outfits], 1)
        ts = self.score_pairs([(t, s) for t, _, s in outfits], 2)
        return (tb + bs + ts) / 3.0

    def fit_threshold(self, outfits, labels) -> None:
        """Pick the compatible/incompatible cut-off that maximises training accuracy."""
        s, y = self.score_outfits(outfits), np.asarray(labels)
        cands = np.unique(s)
        acc = [np.mean((s >= t) == (y == 1)) for t in cands]
        self.threshold = float(cands[int(np.argmax(acc))])

    def predict(self, outfits) -> np.ndarray:
        return (self.score_outfits(outfits) >= self.threshold).astype(int)


class BaselineScorer(BaseScorer):
    name = "baseline"

    def fit(self, outfits, labels):
        self.fit_threshold(outfits, labels)
        return self

    def score_pairs(self, pairs, pair_idx):
        return np.array([harmony(a["colour"], b["colour"]) for a, b in pairs])


class HybridScorer(BaseScorer):
    name = "hybrid"

    def __init__(self, n_components: int = PCA_COMPONENTS, C: float = 1.0,
                 features=("emb", "colour", "pair")):
        """features: any subset of 'emb' (visual embedding), 'colour', 'pair' (pair-type one-hot).
        Used for the ablation study; the proposed model uses all three."""
        self.n_components, self.C, self.features = n_components, C, tuple(features)
        self.pca = self.scaler = self.clf = None

    def _matrix(self, pairs, idxs) -> np.ndarray:
        parts = []
        if "emb" in self.features:
            A = self.pca.transform(np.stack([a["emb"] for a, _ in pairs]))
            B = self.pca.transform(np.stack([b["emb"] for _, b in pairs]))
            cos = np.array([cosine(a["emb"], b["emb"]) for a, b in pairs])[:, None]
            parts += [np.abs(A - B), A * B, cos]
        if "colour" in self.features:
            parts.append(np.array([colour_pair_features(a["colour"], b["colour"]) for a, b in pairs]))
        if "pair" in self.features:
            parts.append(np.eye(len(PAIRS))[idxs])
        return np.hstack(parts)

    def fit(self, outfits, labels):
        if "emb" in self.features:
            uniq = {it["path"]: it["emb"] for o in outfits for it in o}
            E = np.stack(list(uniq.values()))
            self.pca = PCA(n_components=min(self.n_components, E.shape[0] - 1, E.shape[1]),
                           random_state=SEED).fit(E)
        pairs, idxs, ys = [], [], []
        for (t, b, s), y in zip(outfits, labels):
            for idx, pr in enumerate(((t, b), (b, s), (t, s))):
                pairs.append(pr); idxs.append(idx); ys.append(y)
        X = self._matrix(pairs, idxs)
        self.scaler = StandardScaler().fit(X)
        self.clf = LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000)
        self.clf.fit(self.scaler.transform(X), ys)
        self.fit_threshold(outfits, labels)
        return self

    def score_pairs(self, pairs, pair_idx):
        if not pairs:
            return np.array([])
        X = self._matrix(pairs, [pair_idx] * len(pairs))
        return self.clf.predict_proba(self.scaler.transform(X))[:, 1]
