"""Prueba de humo: todo el pipeline con un BOE en miniatura, un LLM falso y embeddings falsos.
No necesita internet, GPU ni API. Ejecuta: pytest -q"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from ragbench import config, embeddings
from ragbench.ingest import boe, chunking
from ragbench.retrievers.structure import extract_refs

FIX = Path(__file__).parent / "fixtures" / "mini_boe.xml"


class FakeEmbedder:
    """Bolsa de palabras con hashing: suficiente para probar que todo encaja."""
    e5 = False
    name = "fake"

    def _enc(self, texts):
        out = np.zeros((len(texts), 256))
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, hash(w) % 256] += 1
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)

    queries = passages = documents = _enc


class FakeReranker:
    def scores(self, query, texts):
        q = set(query.lower().split())
        return [len(q & set(t.lower().split())) for t in texts]


def test_parse_takes_latest_version_and_skips_notes():
    blocks = boe.parse(FIX)
    ids = [b["id"] for b in blocks]
    assert "ni" not in ids
    a38 = next(b for b in blocks if b["id"] == "a38")
    assert a38["articulo"] == "38"
    assert any("treinta días" in p for p in a38["parrafos"])
    assert not any("Ley X" in p for p in a38["parrafos"])


def test_crossrefs_ignore_other_laws():
    refs = extract_refs("Véase el plazo del artículo 59 y el artículo 5 de la Ley 36/2011. Y los artículos 40, 41 y 47.")
    assert refs == {"59", "40", "41", "47"}


def test_full_pipeline(tmp_path, monkeypatch):
    for d in ("DATA_DIR", "RESULTS_DIR", "CACHE_DIR", "ROOT"):
        monkeypatch.setattr(config, d, tmp_path if d == "ROOT" else tmp_path / d.lower())
    config.DATA_DIR.mkdir()
    config.DATA_DIR.joinpath("corpus.json").write_text(
        json.dumps({"boe_id": "mini", "bloques": boe.parse(FIX)}, ensure_ascii=False), encoding="utf-8")
    shutil.copy(Path(__file__).parents[1] / "data" / "preguntas_et.jsonl", config.DATA_DIR / "preguntas_et.jsonl")
    (tmp_path / "README.md").write_text("x\n<!-- RESULTADOS:INICIO -->\n<!-- RESULTADOS:FIN -->\n", encoding="utf-8")
    monkeypatch.setattr(config, "LLM_MODEL", "mock")
    monkeypatch.setattr(config, "JUDGE_MODEL", "mock")
    embeddings.set_embedder(FakeEmbedder())
    embeddings.set_reranker(FakeReranker())

    assert chunking.build("articulo") and chunking.build("ingenuo")

    from ragbench import run
    from ragbench.retrievers import METHODS
    monkeypatch.setattr(sys, "argv", ["run", "--methods", ",".join(METHODS), "--limit", "6", "--fresh"])
    run.main()

    summary = json.loads((config.RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    assert set(summary) == set(METHODS)
    assert summary["bm25"]["recall@k"] is not None
    assert summary["closed_book"]["recall@k"] is None
    assert (config.RESULTS_DIR / "resultados.png").exists()
    assert "| Método |" in (tmp_path / "README.md").read_text(encoding="utf-8")


def test_article_key_spanish_and_galician():
    assert boe.article_key("Artículo 34 bis. Jornada") == "34bis"
    assert boe.article_key("Artigo 12.- Xornada") == "12"
    assert boe.article_key("Disposición adicional primera") is None
