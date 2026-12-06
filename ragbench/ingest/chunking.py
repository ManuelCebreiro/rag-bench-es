"""Dos formas de trocear el corpus. Comparar ambas es parte del experimento.

- "articulo": respeta la estructura de la ley. Cada trozo pertenece a un solo artículo y lleva su título delante.
              Si un artículo es muy largo, se parte por párrafos con un párrafo de solape.
- "ingenuo":  lo que hace mucha gente: pegar todo el texto y cortarlo cada N caracteres con solape,
              sin mirar dónde empieza o acaba un artículo.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from ragbench import config


@dataclass
class Chunk:
    id: str
    text: str
    articulos: list[str] = field(default_factory=list)  # artículos que contiene (para medir Recall)
    bloque_id: str | None = None
    titulo: str = ""


def load_blocks() -> list[dict]:
    path = config.DATA_DIR / "corpus.json"
    if not path.exists():
        raise SystemExit("No existe data/corpus.json. Ejecuta antes: python -m ragbench.ingest.boe")
    return json.loads(path.read_text(encoding="utf-8"))["bloques"]


def by_article(blocks: list[dict], max_chars: int = 1500) -> list[Chunk]:
    chunks: list[Chunk] = []
    for b in blocks:
        head = b["titulo"]
        arts = [b["articulo"]] if b["articulo"] else []
        paras = [p for p in b["parrafos"] if p.strip() != head.strip()]
        current: list[str] = []
        part = 0

        def flush():
            nonlocal part
            if current:
                chunks.append(Chunk(f"{b['id']}#{part}", head + "\n" + "\n".join(current), arts, b["id"], head))
                part += 1

        for p in paras:
            if current and sum(len(x) for x in current) + len(p) > max_chars:
                flush()
                current = current[-1:]  # solape de un párrafo
            current.append(p)
        flush()
    return chunks


def naive(blocks: list[dict], size: int = 1000, overlap: int = 150) -> list[Chunk]:
    # Guardamos qué artículo hay en cada posición del texto para poder medir Recall igualmente.
    text, spans = "", []
    for b in blocks:
        piece = "\n".join(b["parrafos"]) + "\n"
        spans.append((len(text), len(text) + len(piece), b["articulo"]))
        text += piece
    chunks, start, i = [], 0, 0
    while start < len(text):
        end = min(start + size, len(text))
        arts = sorted({a for s, e, a in spans if a and s < end and e > start})
        chunks.append(Chunk(f"naive#{i}", text[start:end], arts))
        if end == len(text):
            break
        start, i = end - overlap, i + 1
    return chunks


def build(strategy: str) -> list[Chunk]:
    blocks = load_blocks()
    if strategy == "articulo":
        return by_article(blocks)
    if strategy == "ingenuo":
        return naive(blocks)
    raise ValueError(strategy)


def full_articles(blocks: list[dict]) -> dict[str, str]:
    """bloque_id -> texto completo del bloque (para el método parent_article)."""
    return {b["id"]: "\n".join(b["parrafos"]) for b in blocks}
