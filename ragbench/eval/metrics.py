"""Métricas. Cada una responde a una pregunta concreta:

Recuperación (¿encontró el sitio correcto?)
  recall@k    De los artículos que hacían falta, ¿qué parte estaba entre los k primeros resultados?
  mrr         ¿En qué posición apareció el primer resultado bueno? (1 = el primero, 0.5 = el segundo...)

Respuesta (¿respondió bien?)
  acierto     Un LLM juez compara con la respuesta correcta. En preguntas SIN respuesta, acierta si dice NO CONSTA.
  f1          Solapamiento de palabras con la respuesta correcta. Métrica clásica y barata, pero tosca.
  fidelidad   ¿Todo lo que afirma sale del contexto recuperado? (si no, se lo está inventando aunque acierte)
  alucinacion En preguntas SIN respuesta: % de veces que se inventa algo en vez de decir NO CONSTA.
  abst_indebida En preguntas CON respuesta: % de veces que dice NO CONSTA (exceso de prudencia).
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

from ragbench.llm import judge_llm


def _norm(s: str) -> str:
    s = "".join(ch for ch in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s)).strip()


def abstained(answer: str) -> bool:
    return "no consta" in _norm(answer)


def recall_at_k(gold: list[str], ranked: list[list[str]], k: int) -> float:
    if not gold:
        return float("nan")
    found = {a for arts in ranked[:k] for a in arts}
    return len(set(gold) & found) / len(set(gold))


def mrr(gold: list[str], ranked: list[list[str]]) -> float:
    if not gold:
        return float("nan")
    for pos, arts in enumerate(ranked, 1):
        if set(arts) & set(gold):
            return 1.0 / pos
    return 0.0


def token_f1(pred: str, gold: str) -> float:
    p, g = _norm(pred).split(), _norm(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


JUDGE_CORRECT = """Evalúa si la RESPUESTA DEL SISTEMA es correcta comparándola con la RESPUESTA DE REFERENCIA.
Es correcta si contiene los datos esenciales de la referencia (cifras, plazos, condiciones) sin contradecirla.
No penalices que sea más larga o esté redactada de otra forma. Sí penaliza cifras o plazos distintos.

PREGUNTA: {q}
RESPUESTA DE REFERENCIA: {gold}
RESPUESTA DEL SISTEMA: {pred}

Devuelve solo un JSON: {{"correcta": true/false, "motivo": "<una frase>"}}"""

JUDGE_FAITHFUL = """¿Todas las afirmaciones de la RESPUESTA están respaldadas por el CONTEXTO?
Ignora si la respuesta es correcta o no: solo importa si sale del contexto o se ha añadido información de fuera.

CONTEXTO:
{ctx}

RESPUESTA: {pred}

Devuelve solo un JSON: {{"fiel": true/false, "motivo": "<una frase>"}}"""


def judge_correct(q: str, gold: str, pred: str) -> tuple[bool, str]:
    r = judge_llm().json(JUDGE_CORRECT.format(q=q, gold=gold, pred=pred), task="judge", max_tokens=150)
    return bool(r.get("correcta")), str(r.get("motivo", ""))


def judge_faithful(ctx: str, pred: str) -> bool | None:
    if not ctx or len(ctx) > 20000:  # contexto enorme (full_context): el juez no lo puede leer bien
        return None
    r = judge_llm().json(JUDGE_FAITHFUL.format(ctx=ctx, pred=pred), task="judge", max_tokens=150)
    return bool(r.get("fiel")) if "fiel" in r else None
