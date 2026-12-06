"""Convierte results/summary.json en algo que se pueda enseñar:
  - results/RESULTADOS.md : tabla completa
  - results/resultados.png: gráfica de acierto vs. recuperación
  - README.md             : la tabla se inserta entre los marcadores <!-- RESULTADOS -->
"""
from __future__ import annotations

import json
import re

from ragbench import config

COLS = [
    ("metodo", "Método"),
    ("acierto", "Acierto"),
    ("ganancia", "Ganancia vs. sin RAG"),
    ("acierto_no_sabidas", "Acierto en lo que no sabía"),
    ("recall@k", "Recall@k"),
    ("mrr", "MRR"),
    ("fidelidad", "Fidelidad"),
    ("alucinacion", "Alucinación ↓"),
    ("abst_indebida", "No responde ↓"),
    ("llamadas_llm", "Llamadas LLM"),
    ("segundos", "Seg/pregunta"),
]
PCT = {"acierto", "recall@k", "fidelidad", "alucinacion", "abst_indebida", "acierto_no_sabidas"}


def add_knowledge_split(summary: dict) -> None:
    """Separa lo que el modelo YA SABÍA de lo que aporta el RAG, usando closed_book como referencia.

    - "no sabidas": preguntas que el modelo falló sin documentos. Acertarlas solo puede venir del RAG.
    - ganancia: acierto del método menos acierto de closed_book (en puntos porcentuales).
    """
    raw = config.RESULTS_DIR / "raw" / "closed_book.jsonl"
    if not raw.exists() or "closed_book" not in summary:
        return
    cb = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines() if line.strip()]
    unknown = {r["id"] for r in cb if not r["correcta"]}
    base = summary["closed_book"].get("acierto") or 0
    for name, s in summary.items():
        path = config.RESULTS_DIR / "raw" / f"{name}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        hits = [r["correcta"] for r in rows if r["id"] in unknown]
        s["acierto_no_sabidas"] = round(sum(hits) / len(hits), 4) if hits else None
        s["ganancia"] = None if name == "closed_book" or s.get("acierto") is None else round((s["acierto"] - base) * 100, 1)
        s["n_no_sabidas"] = len(unknown)


def fmt(key, v):
    if v is None:
        return "—"
    if key == "ganancia":
        return f"{v:+.0f} pts"
    if key in PCT:
        return f"{v * 100:.0f} %"
    if isinstance(v, float):
        return f"{v:.2f}"
    return f"`{v}`" if key == "metodo" else str(v)


def table(summary: dict) -> str:
    rows = sorted(summary.values(), key=lambda s: s.get("acierto") or 0, reverse=True)
    lines = ["| " + " | ".join(h for _, h in COLS) + " |", "|" + "---|" * len(COLS)]
    for s in rows:
        lines.append("| " + " | ".join(fmt(k, s.get(k)) for k, _ in COLS) + " |")
    types = sorted({t for s in rows for t in s.get("acierto_por_tipo", {})})
    if types:
        lines += ["", "**Acierto por tipo de pregunta**", "", "| Método | " + " | ".join(types) + " |", "|" + "---|" * (len(types) + 1)]
        for s in rows:
            lines.append(f"| `{s['metodo']}` | " + " | ".join(fmt("acierto", s["acierto_por_tipo"].get(t)) for t in types) + " |")
    model = {s.get("modelo") for s in rows}
    n = {s.get("n") for s in rows}
    lines += ["", f"_Modelo: {', '.join(map(str, model))} · preguntas: {', '.join(map(str, n))} · k = {config.TOP_K}_"]
    return "\n".join(lines)


def chart(summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sorted(summary.values(), key=lambda s: s.get("acierto") or 0)
    names = [s["metodo"] for s in rows]
    acc = [(s.get("acierto") or 0) * 100 for s in rows]
    rec = [(s.get("recall@k") or 0) * 100 for s in rows]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(rows) + 1.5))
    y = range(len(rows))
    ax.barh([i + 0.2 for i in y], acc, height=0.4, label="Acierto", color="#2b6cb0")
    ax.barh([i - 0.2 for i in y], rec, height=0.4, label="Recall@k", color="#a0aec0")
    for i, v in enumerate(acc):
        ax.text(v + 1, i + 0.2, f"{v:.0f}%", va="center", fontsize=9)
    ax.set_yticks(list(y), names)
    ax.set_xlim(0, 105)
    ax.set_xlabel("%")
    ax.set_title("RAG sobre el Estatuto de los Trabajadores (BOE)")
    ax.legend(loc="lower right", frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "resultados.png", dpi=150)
    plt.close(fig)


def main() -> None:
    summary = json.loads((config.RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    add_knowledge_split(summary)
    md = table(summary)
    n_unknown = next((s.get("n_no_sabidas") for s in summary.values() if s.get("n_no_sabidas") is not None), None)
    if n_unknown is not None:
        md += (f"\n\n_\"Acierto en lo que no sabía\" se calcula solo sobre las {n_unknown} preguntas que el modelo "
               "falló sin documentos (`closed_book`): ahí todo acierto se debe al RAG._")
    (config.RESULTS_DIR / "RESULTADOS.md").write_text("# Resultados\n\n![resultados](resultados.png)\n\n" + md + "\n", encoding="utf-8")
    chart(summary)
    readme = config.ROOT / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        block = f"<!-- RESULTADOS:INICIO -->\n![resultados](results/resultados.png)\n\n{md}\n<!-- RESULTADOS:FIN -->"
        text = re.sub(r"<!-- RESULTADOS:INICIO -->.*?<!-- RESULTADOS:FIN -->", lambda _: block, text, flags=re.S)
        readme.write_text(text, encoding="utf-8")
    print("Informe generado en results/RESULTADOS.md y results/resultados.png (y README actualizado)")


if __name__ == "__main__":
    main()
