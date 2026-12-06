"""Registro de métodos. Para añadir tu propia idea: crea una clase que herede de Method y añádela aquí."""
from ragbench.retrievers.agentic import Agentic
from ragbench.retrievers.basic import BM25, ClosedBook, Dense, DenseNaive, FullContext
from ragbench.retrievers.hybrid import Hybrid, HybridRerank
from ragbench.retrievers.query_llm import HyDE, MultiQuery
from ragbench.retrievers.structure import CrossRefGraph, ParentArticle

ALL = [
    ClosedBook,
    BM25,
    DenseNaive,
    Dense,
    Hybrid,
    HybridRerank,
    HyDE,
    MultiQuery,
    ParentArticle,
    CrossRefGraph,
    Agentic,
    FullContext,
]
METHODS = {m.name: m for m in ALL}
# full_context no se ejecuta por defecto: necesita un modelo con contexto muy largo.
DEFAULT = [m.name for m in ALL if m.name != "full_context"]
