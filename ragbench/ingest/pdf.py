"""Alternativa: usar cualquier PDF propio como corpus.

Si el PDF es una norma (tiene 'Artículo N.'), se trocea por artículos para poder medir Recall por artículo.
Si no, se guarda como un único bloque y se trocea después por tamaño.

Uso: python -m ragbench.ingest.pdf ruta/al/documento.pdf
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader

from ragbench import config
from ragbench.ingest.boe import article_key

ART_RE = re.compile(r"(?m)^\s*((?:Art[íi]culo|Artigo)\s+\d+(?:\s*(?:bis|ter|quater))?\.?[^\n]*)")


def parse(pdf_path: Path) -> list[dict]:
    text = "\n".join(page.extract_text() or "" for page in PdfReader(str(pdf_path)).pages)
    parts = ART_RE.split(text)
    if len(parts) < 3:
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        return [{"id": "doc", "tipo": "documento", "titulo": pdf_path.stem, "articulo": None, "fecha": None, "parrafos": paras}]
    blocks = []
    for i in range(1, len(parts), 2):
        titulo = parts[i].strip()
        body = parts[i + 1] if i + 1 < len(parts) else ""
        paras = [titulo] + [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n(?=\d+\.\s)", body) if p.strip()]
        blocks.append({"id": f"b{i}", "tipo": "precepto", "titulo": titulo, "articulo": article_key(titulo), "fecha": None, "parrafos": paras})
    return blocks


def main() -> None:
    pdf = Path(sys.argv[1])
    blocks = parse(pdf)
    out = config.DATA_DIR / "corpus.json"
    out.write_text(json.dumps({"boe_id": pdf.stem, "bloques": blocks}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"OK: {len(blocks)} bloques -> {out}")


if __name__ == "__main__":
    main()
