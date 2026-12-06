"""Piezas comunes: el resultado de una búsqueda, los índices BM25 y vectorial, y la fusión RRF.

Todos los métodos devuelven lo mismo: una lista ORDENADA de Passage. Así el evaluador
puede medir a todos igual (Recall@k, MRR) y el generador recibe siempre el mismo formato.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np

from ragbench import config
from ragbench.ingest.chunking import Chunk


@dataclass
class Passage:
    text: str
    articulos: list[str] = field(default_factory=list)
    score: float = 0.0
    key: str = ""  # para deduplicar


class Method:
    """Interfaz que implementa cada tipo de RAG."""

    name = "base"
    description = ""
    chunking: str | None = "articulo"  # qué troceado necesita (None = ninguno)
    measures_retrieval = True  # False si no tiene sentido medir Recall (closed_book, full_context)

    def setup(self, chunks: list[Chunk], blocks: list[dict]) -> None:
        self.chunks, self.blocks = chunks, blocks

    def retrieve(self, question: str) -> list[Passage]:
        raise NotImplementedError


def to_passage(c: Chunk, score: float = 0.0) -> Passage:
    return Passage(c.text, list(c.articulos), score, c.id)


# --------------------------------------------------------------------------- BM25 (búsqueda por palabras)

_STOP = set(
    "a al algo ante antes como con contra cual cuando de del desde donde durante e el ella ellas ellos en entre era "
    "es esa ese eso esta este esto estos fue ha han hasta hay la las le les lo los mas me mi muy no nos o otra otro "
    "para pero por que qué quien se segun según ser si sin sobre su sus tambien también tiene tienen u un una uno "
    "unos y ya".split()
)


def _strip_accents(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


def tokenize(text: str) -> list[str]:
    import snowballstemmer

    stem = tokenize._stem = getattr(tokenize, "_stem", None) or snowballstemmer.stemmer("spanish")
    words = re.findall(r"\w+", _strip_accents(text.lower()))
    return stem.stemWords([w for w in words if w not in _STOP])


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int) -> list[Passage]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [to_passage(self.chunks[i], float(scores[i])) for i in top]


# --------------------------------------------------------------------------- Vectorial (búsqueda por significado)


class DenseIndex:
    """Sin base de datos vectorial: con unos miles de trozos, numpy en memoria es igual de exacto y más simple."""

    def __init__(self, chunks: list[Chunk]):
        from ragbench.embeddings import get_embedder

        self.chunks = chunks
        self.emb = get_embedder()
        self.matrix = self.emb.passages([c.text for c in chunks])

    def search_vec(self, qvec: np.ndarray, k: int) -> list[Passage]:
        scores = self.matrix @ qvec
        top = np.argsort(-scores)[:k]
        return [to_passage(self.chunks[i], float(scores[i])) for i in top]

    def search(self, query: str, k: int) -> list[Passage]:
        return self.search_vec(self.emb.queries([query])[0], k)


# --------------------------------------------------------------------------- Fusión


def rrf(rankings: list[list[Passage]], k: int, c: int = 60) -> list[Passage]:
    """Reciprocal Rank Fusion: puntuación = suma de 1/(c + posición). Combina listas sin calibrar puntuaciones."""
    score: dict[str, float] = {}
    best: dict[str, Passage] = {}
    for ranking in rankings:
        for pos, p in enumerate(ranking):
            score[p.key] = score.get(p.key, 0.0) + 1.0 / (c + pos + 1)
            best.setdefault(p.key, p)
    order = sorted(score, key=score.get, reverse=True)[:k]
    return [Passage(best[key].text, best[key].articulos, score[key], key) for key in order]


# --------------------------------------------------------------------------- Caché de índices por troceado

_bm25: dict[int, BM25Index] = {}
_dense: dict[int, DenseIndex] = {}


def bm25_for(chunks: list[Chunk]) -> BM25Index:
    if id(chunks) not in _bm25:
        _bm25[id(chunks)] = BM25Index(chunks)
    return _bm25[id(chunks)]


def dense_for(chunks: list[Chunk]) -> DenseIndex:
    if id(chunks) not in _dense:
        _dense[id(chunks)] = DenseIndex(chunks)
    return _dense[id(chunks)]


def hybrid_search(chunks: list[Chunk], query: str, k: int, pool: int = 30) -> list[Passage]:
    return rrf([bm25_for(chunks).search(query, pool), dense_for(chunks).search(query, pool)], k)


def rerank(query: str, passages: list[Passage], k: int) -> list[Passage]:
    from ragbench.embeddings import get_reranker

    if not passages:
        return []
    scores = get_reranker().scores(query, [p.text for p in passages])
    ranked = sorted(zip(scores, passages), key=lambda x: x[0], reverse=True)[:k]
    return [Passage(p.text, p.articulos, s, p.key) for s, p in ranked]


TOP_K = config.TOP_K
