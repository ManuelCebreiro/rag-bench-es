"""Ejecuta el benchmark: cada método x cada pregunta -> buscar, responder, medir.

Ejemplos:
  python -m ragbench.run                                # todos los métodos por defecto
  python -m ragbench.run --methods bm25,hybrid_rerank   # solo algunos
  python -m ragbench.run --limit 10                     # prueba rápida con 10 preguntas
  python -m ragbench.run --only-reviewed                # solo preguntas revisadas a mano
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from statistics import mean

from ragbench import config
from ragbench.eval import metrics
from ragbench.generate import answer
from ragbench.ingest.chunking import build, load_blocks
from ragbench.llm import answer_llm
from ragbench.retrievers import DEFAULT, METHODS


def load_questions(path: Path, limit: int | None, only_reviewed: bool) -> list[dict]:
    qs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if only_reviewed:
        qs = [q for q in qs if q.get("revisada")]
    return qs[:limit] if limit else qs


def run_method(name: str, questions: list[dict], blocks, chunk_cache) -> list[dict]:
    method = METHODS[name]()
    chunks = []
    if method.chunking:
        chunk_cache.setdefault(method.chunking, build(method.chunking))
        chunks = chunk_cache[method.chunking]
    method.setup(chunks, blocks)

    rows = []
    for i, q in enumerate(questions, 1):
        answer_llm().reset_usage()
        t0 = time.perf_counter()
        passages = method.retrieve(q["pregunta"])
        pred, ctx = answer(q["pregunta"], passages, name)
        seconds = time.perf_counter() - t0
        usage = answer_llm().reset_usage()

        gold_arts = q.get("articulos", [])
        ranked = [p.articulos for p in passages]
        sin_respuesta = q["tipo"] == "sin_respuesta"
        abst = metrics.abstained(pred)
        if sin_respuesta:
            correct, why = abst, "debía decir NO CONSTA"
        elif abst:
            correct, why = False, "dijo NO CONSTA"
        else:
            correct, why = metrics.judge_correct(q["pregunta"], q["respuesta"], pred)

        rows.append(
            {
                "id": q["id"],
                "tipo": q["tipo"],
                "pregunta": q["pregunta"],
                "referencia": q["respuesta"],
                "respuesta": pred,
                "correcta": correct,
                "motivo_juez": why,
                "abstiene": abst,
                "recall@k": metrics.recall_at_k(gold_arts, ranked, config.TOP_K) if method.measures_retrieval else None,
                "mrr": metrics.mrr(gold_arts, ranked) if method.measures_retrieval else None,
                "f1": None if sin_respuesta else metrics.token_f1(pred, q["respuesta"]),
                "fiel": None if (abst or name == "closed_book") else metrics.judge_faithful(ctx, pred),
                "articulos_recuperados": ranked,
                "llamadas_llm": usage.calls,
                "tokens": usage.prompt_tokens + usage.completion_tokens,
                "segundos": round(seconds, 2),
            }
        )
        print(f"  [{name}] {i}/{len(questions)} {'✓' if correct else '✗'} {q['id']}", flush=True)
    return rows


def _avg(values) -> float | None:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return round(mean(vals), 4) if vals else None


def summarize(name: str, rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["tipo"] != "sin_respuesta"]
    unanswerable = [r for r in rows if r["tipo"] == "sin_respuesta"]
    by_type = {}
    for t in sorted({r["tipo"] for r in rows}):
        by_type[t] = _avg(float(r["correcta"]) for r in rows if r["tipo"] == t)
    return {
        "metodo": name,
        "descripcion": METHODS[name].description,
        "n": len(rows),
        "acierto": _avg(float(r["correcta"]) for r in rows),
        "acierto_por_tipo": by_type,
        "recall@k": _avg(r["recall@k"] for r in answerable),
        "mrr": _avg(r["mrr"] for r in answerable),
        "f1": _avg(r["f1"] for r in answerable),
        "fidelidad": _avg(None if r["fiel"] is None else float(r["fiel"]) for r in rows),
        "alucinacion": _avg(float(not r["abstiene"]) for r in unanswerable),
        "abst_indebida": _avg(float(r["abstiene"]) for r in answerable),
        "llamadas_llm": _avg(r["llamadas_llm"] for r in rows),
        "tokens": _avg(r["tokens"] for r in rows),
        "segundos": _avg(r["segundos"] for r in rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default=",".join(DEFAULT), help=f"Disponibles: {', '.join(METHODS)}")
    ap.add_argument("--questions", default=str(config.DATA_DIR / "preguntas_et.jsonl"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only-reviewed", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="Borra los resultados anteriores de la tabla")
    args = ap.parse_args()

    questions = load_questions(Path(args.questions), args.limit, args.only_reviewed)
    blocks = load_blocks()
    names = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [n for n in names if n not in METHODS]
    if unknown:
        raise SystemExit(f"Métodos desconocidos: {unknown}. Disponibles: {list(METHODS)}")

    print(f"{len(questions)} preguntas · {len(names)} métodos · LLM={config.LLM_MODEL} · juez={config.JUDGE_MODEL}")
    raw_dir = config.RESULTS_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_path = config.RESULTS_DIR / "summary.json"
    keep = summary_path.exists() and not args.fresh
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if keep else {}
    chunk_cache: dict = {}

    for name in names:
        rows = run_method(name, questions, blocks, chunk_cache)
        (raw_dir / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
        )
        summary[name] = summarize(name, rows)
        summary[name]["modelo"] = config.LLM_MODEL
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        s = summary[name]
        print(f"→ {name}: acierto={s['acierto']} recall@k={s['recall@k']} alucinación={s['alucinacion']}\n")

    from ragbench.report import main as report

    report()


if __name__ == "__main__":
    main()
