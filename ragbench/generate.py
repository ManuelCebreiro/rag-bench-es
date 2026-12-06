"""Paso final de todos los métodos: el LLM responde a partir de lo recuperado. Mismo prompt para todos."""
from __future__ import annotations

from ragbench import config
from ragbench.llm import answer_llm
from ragbench.retrievers.base import Passage

SYSTEM_RAG = (
    "Eres un asistente jurídico. Respondes en español, de forma breve y precisa, usando SOLO la información del "
    "contexto. Indica entre corchetes el artículo en que te basas, por ejemplo [art. 38]. "
    "Si la respuesta no está en el contexto, responde exactamente: NO CONSTA"
)
SYSTEM_CLOSED = (
    "Eres un asistente jurídico experto en el Estatuto de los Trabajadores español. Respondes en español, de forma "
    "breve y precisa. Si no lo sabes con seguridad o la ley no lo regula, responde exactamente: NO CONSTA"
)


def build_context(passages: list[Passage], budget: int) -> str:
    parts, used = [], 0
    for i, p in enumerate(passages, 1):
        block = f"[{i}] {p.text}"
        if used + len(block) > budget:
            block = block[: max(0, budget - used)]
        if not block:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def answer(question: str, passages: list[Passage], method_name: str) -> tuple[str, str]:
    """Devuelve (respuesta, contexto usado)."""
    if method_name == "closed_book":
        return answer_llm().complete(f"Pregunta: {question}", system=SYSTEM_CLOSED), ""
    budget = config.FULL_CONTEXT_CHAR_BUDGET if method_name == "full_context" else config.CONTEXT_CHAR_BUDGET
    context = build_context(passages, budget)
    prompt = f"<contexto>\n{context}\n</contexto>\n\nPregunta: {question}"
    return answer_llm().complete(prompt, system=SYSTEM_RAG), context
