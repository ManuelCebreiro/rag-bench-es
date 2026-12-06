"""Descarga una norma consolidada del BOE y la convierte en una lista de bloques (artículos, disposiciones...).

API oficial: https://www.boe.es/datosabiertos/api/api.php
Endpoint usado: /datosabiertos/api/legislacion-consolidada/id/{id}/texto  (solo XML)

Estructura de la respuesta:
  response > data > texto > bloque(id, tipo, titulo) > version(fecha_publicacion, ...) > <p class="...">
Cada bloque puede tener varias versiones (redacciones históricas). Nos quedamos con la última = texto vigente.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from lxml import etree

from ragbench import config

API = "https://www.boe.es/datosabiertos/api/legislacion-consolidada/id/{id}/texto"


def download(boe_id: str = config.BOE_ID) -> Path:
    import requests

    out = config.RAW_DIR / f"{boe_id}.xml"
    out.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(API.format(id=boe_id), headers={"Accept": "application/xml"}, timeout=120)
    resp.raise_for_status()
    out.write_bytes(resp.content)
    return out


def article_key(titulo: str) -> str | None:
    """'Artículo 34 bis. Jornada' -> '34bis'. Devuelve None si el bloque no es un artículo."""
    m = re.match(r"\s*(?:Art[íi]culo|Artigo)\s+(\d+)\s*(bis|ter|quater)?", titulo, flags=re.I)
    if not m:
        return None
    return m.group(1) + (m.group(2) or "").lower()


def _clean(text: str) -> str:
    return re.sub(r"[ \t ]+", " ", text).strip()


def parse(xml_path: Path) -> list[dict]:
    root = etree.parse(str(xml_path)).getroot()
    blocks = []
    for bloque in root.iter("bloque"):
        tipo = bloque.get("tipo", "")
        if tipo in {"nota_inicial", "firma", "encabezado"}:
            continue
        versions = bloque.findall("version")
        if not versions:
            continue
        latest = max(versions, key=lambda v: v.get("fecha_publicacion", ""))
        paragraphs = []
        for el in latest.iter("p", "td"):
            # Las notas al pie del BOE (dentro de <blockquote>) dicen qué ley modificó el artículo: no son contenido.
            if any(anc.tag == "blockquote" for anc in el.iterancestors()):
                continue
            txt = _clean("".join(el.itertext()))
            if txt:
                paragraphs.append(txt)
        if not paragraphs:
            continue
        titulo = bloque.get("titulo", "")
        blocks.append(
            {
                "id": bloque.get("id"),
                "tipo": tipo,
                "titulo": titulo,
                "articulo": article_key(titulo),
                "fecha": latest.get("fecha_publicacion"),
                "parrafos": paragraphs,
            }
        )
    return blocks


def main() -> None:
    boe_id = sys.argv[1] if len(sys.argv) > 1 else config.BOE_ID
    xml = config.RAW_DIR / f"{boe_id}.xml"
    if not xml.exists():
        print(f"Descargando {boe_id} del BOE...")
        xml = download(boe_id)
    blocks = parse(xml)
    out = config.DATA_DIR / "corpus.json"
    out.write_text(json.dumps({"boe_id": boe_id, "bloques": blocks}, ensure_ascii=False, indent=1), encoding="utf-8")
    n_art = sum(1 for b in blocks if b["articulo"])
    n_chars = sum(len(p) for b in blocks for p in b["parrafos"])
    print(f"OK: {len(blocks)} bloques ({n_art} artículos, {n_chars:,} caracteres) -> {out}")


if __name__ == "__main__":
    main()
