"""Embeddings y reranker locales (sentence-transformers). Funcionan en CPU; con GPU van más rápido.

Los vectores del corpus se guardan en data/cache para no recalcularlos en cada ejecución.
"""
from __future__ import annotations

import hashlib

import numpy as np

from ragbench import config


class Embedder:
    def __init__(self, model_name: str = config.EMB_MODEL):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name)
        self.e5 = "e5" in model_name.lower()  # los modelos E5 necesitan prefijos "query:" / "passage:"

    def _enc(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False))

    def queries(self, texts: list[str]) -> np.ndarray:
        return self._enc([f"query: {t}" if self.e5 else t for t in texts])

    def documents(self, texts: list[str]) -> np.ndarray:
        """Como passages() pero sin caché (para textos generados al vuelo, p. ej. HyDE)."""
        return self._enc([f"passage: {t}" if self.e5 else t for t in texts])

    def passages(self, texts: list[str]) -> np.ndarray:
        key = hashlib.sha1((self.name + "\x00".join(texts)).encode()).hexdigest()[:16]
        path = config.CACHE_DIR / f"emb_{key}.npy"
        if path.exists():
            return np.load(path)
        vecs = self._enc([f"passage: {t}" if self.e5 else t for t in texts])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
        return vecs


class Reranker:
    def __init__(self, model_name: str = config.RERANK_MODEL):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, max_length=512)

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, t) for t in texts], show_progress_bar=False)]


_embedder = None
_reranker = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = Reranker()
    return _reranker


def set_embedder(e) -> None:
    """Para tests: inyectar un embedder falso."""
    global _embedder
    _embedder = e


def set_reranker(r) -> None:
    global _reranker
    _reranker = r
