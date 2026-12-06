"""RAG agéntico: el LLM decide qué buscar, mira lo que encuentra y decide si necesita buscar más."""
from __future__ import annotations

from ragbench.llm import answer_llm
from ragbench.retrievers.base import TOP_K, Method, hybrid_search, rerank

PROMPT = """Estás investigando en el Estatuto de los Trabajadores para responder una pregunta.

Pregunta: {question}

Fragmentos encontrados hasta ahora:
{found}

¿Tienes ya todo lo necesario para responder? Contesta SOLO con un JSON:
- Si te falta información: {{"accion": "buscar", "consulta": "<qué buscar ahora, en pocas palabras>"}}
- Si ya puedes responder (o el dato no va a estar en la ley): {{"accion": "responder"}}"""


class Agentic(Method):
    name = "agentic"
    description = (
        "Bucle de hasta 3 búsquedas: el LLM lee lo encontrado y decide la siguiente consulta. "
        "Pensado para preguntas de varios saltos. Más caro: varias llamadas al LLM por pregunta."
    )
    max_steps = 3

    def retrieve(self, question):
        llm = answer_llm()
        found = rerank(question, hybrid_search(self.chunks, question, 30), TOP_K)
        seen = {p.key for p in found}
        for _ in range(self.max_steps - 1):
            summary = "\n".join(f"- {p.text[:300]}" for p in found) or "(nada)"
            decision = llm.json(PROMPT.format(question=question, found=summary), task="agent", max_tokens=100)
            if decision.get("accion") != "buscar" or not decision.get("consulta"):
                break
            new = rerank(decision["consulta"], hybrid_search(self.chunks, decision["consulta"], 30), 3)
            added = [p for p in new if p.key not in seen]
            if not added:
                break
            seen.update(p.key for p in added)
            found.extend(added)
        return found
