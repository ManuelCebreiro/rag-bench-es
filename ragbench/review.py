"""Revisión humana de preguntas, una a una, con el texto del artículo delante.
Esto es lo que da valor al benchmark: preguntas comprobadas por una persona.

Uso: python -m ragbench.review                       (revisa data/preguntas_et.jsonl)
     python -m ragbench.review preguntas_generadas.jsonl
Teclas: [s] correcta  [e] editar respuesta  [b] borrar pregunta  [q] guardar y salir  [Enter] saltar
"""
from __future__ import annotations

import json
import sys
import textwrap

from ragbench import config
from ragbench.ingest.chunking import load_blocks


def main() -> None:
    path = config.DATA_DIR / (sys.argv[1] if len(sys.argv) > 1 else "preguntas_et.jsonl")
    qs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    arts = {b["articulo"]: "\n".join(b["parrafos"]) for b in load_blocks() if b["articulo"]}
    keep = []
    stop = False
    for q in qs:
        if stop or q.get("revisada"):
            keep.append(q)
            continue
        print("\n" + "=" * 80)
        for a in q.get("articulos", []):
            print(f"--- Artículo {a} ---")
            print(textwrap.fill(arts.get(a, "(no encontrado en el corpus)")[:3000], 100))
        print(f"\n[{q['id']} · {q['tipo']}] {q['pregunta']}\nRESPUESTA: {q['respuesta']}")
        op = input("[s]í / [e]ditar / [b]orrar / [q]salir / Enter=saltar > ").strip().lower()
        if op == "s":
            q["revisada"] = True
        elif op == "e":
            q["respuesta"] = input("Nueva respuesta: ").strip() or q["respuesta"]
            q["revisada"] = True
        elif op == "b":
            continue
        elif op == "q":
            stop = True
        keep.append(q)
    path.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in keep) + "\n", encoding="utf-8")
    print(f"Guardado. Revisadas: {sum(q.get('revisada', False) for q in keep)}/{len(keep)}")


if __name__ == "__main__":
    main()
