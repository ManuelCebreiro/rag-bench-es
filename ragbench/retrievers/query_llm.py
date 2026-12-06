"""Métodos que usan el LLM para mejorar la PREGUNTA antes de buscar."""
from __future__ import annotations

from ragbench.llm import answer_llm
from ragbench.retrievers.base import TOP_K, Method, dense_for, hybrid_search, rerank, rrf


class HyDE(Method):
    name = "hyde"
    description = (
        "HyDE: el LLM inventa una respuesta 'hipotética' con estilo de ley y se busca por parecido a ese texto, "
        "no a la pregunta. Las preguntas y los artículos se escriben distinto; así se acercan."
    )

    def retrieve(self, question):
        fake = answer_llm().complete(
            "Escribe un párrafo breve, con el estilo de un artículo del Estatuto de los Trabajadores, "
            f"que respondería a esta pregunta. No expliques nada más.\n\nPregunta: {question}",
            task="hyde",
            max_tokens=200,
        )
        index = dense_for(self.chunks)
        return index.search_vec(index.emb.documents([fake])[0], TOP_K)


class MultiQuery(Method):
    name = "multiquery"
    description = (
        "El LLM reformula la pregunta de 3 maneras (sinónimos, términos jurídicos, subpreguntas). "
        "Se busca con todas y se fusionan resultados. Ayuda en preguntas que mezclan varios temas."
    )

    def retrieve(self, question):
        raw = answer_llm().complete(
            "Reescribe la siguiente pregunta de 3 formas distintas para buscarla en el Estatuto de los Trabajadores. "
            "Usa vocabulario jurídico y, si la pregunta mezcla varios temas, separa cada tema en una línea. "
            "Devuelve solo las 3 líneas, sin numerar.\n\n"
            f"{question}",
            task="queries",
            max_tokens=200,
        )
        queries = [question] + [q.strip("-•0123456789. ").strip() for q in raw.splitlines() if q.strip()][:3]
        fused = rrf([hybrid_search(self.chunks, q, 20) for q in queries], 20)
        return rerank(question, fused, TOP_K)
