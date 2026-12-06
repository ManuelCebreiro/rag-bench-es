"""Métodos que aprovechan la ESTRUCTURA del documento (artículos y referencias entre ellos)."""
from __future__ import annotations

import re

from ragbench.ingest.chunking import full_articles
from ragbench.ingest.boe import article_key
from ragbench.retrievers.base import TOP_K, Method, Passage, hybrid_search, rerank


class ParentArticle(Method):
    name = "parent_article"
    description = (
        "Busca con trozos pequeños (precisos) pero entrega al LLM el ARTÍCULO COMPLETO al que pertenecen. "
        "Evita respuestas a medias cuando el dato está repartido por el artículo."
    )

    def setup(self, chunks, blocks):
        super().setup(chunks, blocks)
        self.full = full_articles(blocks)
        self.by_chunk = {c.id: c.bloque_id for c in chunks}

    def retrieve(self, question):
        hits = rerank(question, hybrid_search(self.chunks, question, 30), TOP_K * 2)
        out, seen = [], set()
        for h in hits:
            bid = self.by_chunk.get(h.key)
            if bid in seen:
                continue
            seen.add(bid)
            out.append(Passage(self.full[bid], h.articulos, h.score, bid))
            if len(out) == TOP_K:
                break
        return out


# "artículo 49", "artículos 40, 41 y 47", "artículo 34 bis"
_REF = re.compile(r"art[íi]culos?\s+((?:\d+(?:\s*(?:bis|ter))?(?:\s*(?:,|y|e|o)\s*)?)+)", re.I)
# Si justo después pone "de la Ley ...", la referencia es a OTRA norma: la ignoramos.
_OTHER_LAW = re.compile(r"^[^.;]{0,40}?\bde\s+(?:la|el|esta)?\s*(?:Ley|Real Decreto|Código|Directiva|Reglamento|Convenio)", re.I)


def extract_refs(text: str) -> set[str]:
    refs = set()
    for m in _REF.finditer(text):
        after = re.split(r"art[íi]culo", text[m.end() : m.end() + 60], maxsplit=1, flags=re.I)[0]
        if _OTHER_LAW.match(after):
            continue
        for num in re.findall(r"\d+(?:\s*(?:bis|ter))?", m.group(1)):
            refs.add(article_key("Artículo " + num))
    return refs


class CrossRefGraph(Method):
    name = "crossref_graph"
    description = (
        "GraphRAG ligero y sin coste de LLM: se construye un grafo con las referencias entre artículos "
        "('según el artículo 49...'). Tras buscar, se añaden los artículos citados por los encontrados."
    )

    def setup(self, chunks, blocks):
        super().setup(chunks, blocks)
        self.graph: dict[str, set[str]] = {}
        self.first_chunk: dict[str, object] = {}
        for c in chunks:
            for a in c.articulos:
                self.first_chunk.setdefault(a, c)
                self.graph.setdefault(a, set()).update(r for r in extract_refs(c.text) if r != a)

    def retrieve(self, question):
        hits = rerank(question, hybrid_search(self.chunks, question, 30), TOP_K)
        out = list(hits)
        have = {a for h in hits for a in h.articulos}
        for h in hits[:3]:  # vecinos de los 3 mejores resultados
            for a in h.articulos:
                for ref in sorted(self.graph.get(a, ())):
                    if ref in have or ref not in self.first_chunk:
                        continue
                    have.add(ref)
                    c = self.first_chunk[ref]
                    out.append(Passage(c.text, list(c.articulos), 0.0, c.id))
        return out[: TOP_K + 3]
