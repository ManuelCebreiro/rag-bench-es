"""Configuración central. Todo se puede cambiar con variables de entorno o un archivo .env."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = ROOT / "results"


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def env(name: str, default: str) -> str:
    return os.environ.get(name, default)


# --- Norma del BOE que se usa como corpus -------------------------------------
# BOE-A-2015-11430 = Real Decreto Legislativo 2/2015, Estatuto de los Trabajadores
BOE_ID = env("BOE_ID", "BOE-A-2015-11430")

# --- LLM que responde (cualquier API compatible con OpenAI: Ollama, OpenAI, Groq...)
LLM_BASE_URL = env("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = env("LLM_API_KEY", "ollama")
LLM_MODEL = env("LLM_MODEL", "qwen2.5:7b")  # "mock" = respuestas falsas para probar el pipeline

# --- LLM juez (idealmente uno más potente que el que responde)
JUDGE_BASE_URL = env("JUDGE_BASE_URL", LLM_BASE_URL)
JUDGE_API_KEY = env("JUDGE_API_KEY", LLM_API_KEY)
JUDGE_MODEL = env("JUDGE_MODEL", LLM_MODEL)

# --- Modelos locales de búsqueda (se descargan solos de Hugging Face la primera vez)
EMB_MODEL = env("EMB_MODEL", "intfloat/multilingual-e5-small")
RERANK_MODEL = env("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")

# --- Parámetros comunes a todos los métodos (para que la comparación sea justa)
TOP_K = int(env("TOP_K", "5"))
CONTEXT_CHAR_BUDGET = int(env("CONTEXT_CHAR_BUDGET", "12000"))
FULL_CONTEXT_CHAR_BUDGET = int(env("FULL_CONTEXT_CHAR_BUDGET", "400000"))
