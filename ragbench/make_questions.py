"""Genera preguntas nuevas con un LLM a partir de artículos al azar. Salen con revisada=false:
hay que revisarlas a mano con `python -m ragbench.review` antes de fiarse de ellas.

Uso: python -m ragbench.make_questions --n 20
"""
from __future__ import annotations

import argparse
import json
import random
import re

from ragbench import config
from ragbench.ingest.chunking import load_blocks
from ragbench.llm import judge_llm

PROMPT = """Este es un artículo del Estatuto de los Trabajadores:

{texto}

Escribe 2 preguntas que haría una persona normal (no un abogado) cuya respuesta esté en este artículo.
Las respuestas deben ser concretas (cifras, plazos, condiciones) y salir SOLO del texto.
Devuelve solo un JSON: [{{"pregunta": "...", "respuesta": "...", "tipo": "simple"}}, ...]"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="número de artículos a usar (2 preguntas por artículo)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    arts = [b for b in load_blocks() if b["articulo"] and sum(len(p) for p in b["parrafos"]) > 300]
    random.Random(args.seed).shuffle(arts)
    out = config.DATA_DIR / "preguntas_generadas.jsonl"
    llm = judge_llm()  # el modelo más potente que tengas configurado
    n = 0
    with out.open("a", encoding="utf-8") as f:
        for b in arts[: args.n]:
            raw = llm.complete(PROMPT.format(texto="\n".join(b["parrafos"])[:6000]), task="questions", max_tokens=600)
            m = re.search(r"\[.*\]", raw, flags=re.S)
            try:
                items = json.loads(m.group(0)) if m else []
            except json.JSONDecodeError:
                items = []
            for it in items:
                n += 1
                f.write(json.dumps({
                    "id": f"gen_{b['articulo']}_{n}", "tipo": it.get("tipo", "simple"),
                    "pregunta": it["pregunta"], "respuesta": it["respuesta"],
                    "articulos": [b["articulo"]], "revisada": False,
                }, ensure_ascii=False) + "\n")
            print(f"Artículo {b['articulo']}: {len(items)} preguntas")
    print(f"{n} preguntas añadidas a {out}. Revísalas con: python -m ragbench.review {out.name}")


if __name__ == "__main__":
    main()
