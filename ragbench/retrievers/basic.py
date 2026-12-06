"""Líneas base: sin RAG, solo palabras, solo vectores y todo el documento de golpe."""
from __future__ import annotations

from ragbench import config
from ragbench.retrievers.base import TOP_K, Method, Passage, bm25_for, dense_for


class ClosedBook(Method):
    name = "closed_book"
    description = "Sin documentos: el modelo responde con lo que ya sabe. Mide cuánto aporta realmente el RAG."
    chunking = None
    measures_retrieval = False

    def retrieve(self, question):
        return []


class BM25(Method):
    name = "bm25"
    description = "Búsqueda clásica por palabras (BM25 con stemming en español). Rápida y sin GPU."

    def retrieve(self, question):
        return bm25_for(self.chunks).search(question, TOP_K)


class DenseNaive(Method):
    name = "dense_naive"
    description = "RAG 'de tutorial': trozos de 1000 caracteres sin respetar artículos + búsqueda vectorial."
    chunking = "ingenuo"

    def retrieve(self, question):
        return dense_for(self.chunks).search(question, TOP_K)


class Dense(Method):
    name = "dense"
    description = "Búsqueda vectorial con trozos que respetan los artículos de la ley."

    def retrieve(self, question):
        return dense_for(self.chunks).search(question, TOP_K)


class FullContext(Method):
    name = "full_context"
    description = "Sin búsqueda: mete la ley entera en el prompt. Solo para modelos de contexto largo (128k+)."
    chunking = None
    measures_retrieval = False

    def retrieve(self, question):
        text, out = 0, []
        for b in self.blocks:
            body = "\n".join(b["parrafos"])
            if text + len(body) > config.FULL_CONTEXT_CHAR_BUDGET:
                break
            text += len(body)
            out.append(Passage(body, [b["articulo"]] if b["articulo"] else [], 0.0, b["id"]))
        return out
