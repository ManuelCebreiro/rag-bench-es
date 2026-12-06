"""Búsqueda híbrida y reranking: lo que mejor suele funcionar hoy en producción."""
from __future__ import annotations

from ragbench.retrievers.base import TOP_K, Method, hybrid_search, rerank


class Hybrid(Method):
    name = "hybrid"
    description = "BM25 + vectores combinados con Reciprocal Rank Fusion."

    def retrieve(self, question):
        return hybrid_search(self.chunks, question, TOP_K)


class HybridRerank(Method):
    name = "hybrid_rerank"
    description = "Híbrida para sacar 30 candidatos y un cross-encoder que los reordena y se queda con los mejores."

    def retrieve(self, question):
        return rerank(question, hybrid_search(self.chunks, question, 30), TOP_K)
