"""Cliente LLM mínimo para cualquier API compatible con OpenAI (Ollama, OpenAI, Groq, OpenRouter, vLLM, LM Studio...).

Cuenta llamadas y tokens para poder comparar el COSTE de cada método, no solo su acierto.
Con LLM_MODEL=mock no llama a nada: devuelve respuestas falsas para probar el pipeline sin GPU ni API.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from ragbench import config


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


class LLM:
    def __init__(self, model: str, base_url: str, api_key: str):
        self.model = model
        self.usage = Usage()
        self._client = None
        if model != "mock":
            from openai import OpenAI

            self._client = OpenAI(base_url=base_url, api_key=api_key)

    def reset_usage(self) -> Usage:
        old, self.usage = self.usage, Usage()
        return old

    def complete(self, prompt: str, task: str = "answer", system: str | None = None, max_tokens: int = 512) -> str:
        t0 = time.perf_counter()
        self.usage.calls += 1
        if self._client is None:
            out = _mock(prompt, task)
            self.usage.prompt_tokens += len(prompt) // 4
            self.usage.completion_tokens += len(out) // 4
        else:
            messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
            resp = self._client.chat.completions.create(
                model=self.model, messages=messages, temperature=0, max_tokens=max_tokens
            )
            out = resp.choices[0].message.content or ""
            if resp.usage:
                self.usage.prompt_tokens += resp.usage.prompt_tokens or 0
                self.usage.completion_tokens += resp.usage.completion_tokens or 0
        self.usage.seconds += time.perf_counter() - t0
        # Algunos modelos razonadores devuelven <think>...</think>: lo quitamos.
        return re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()

    def json(self, prompt: str, task: str, **kw) -> dict:
        raw = self.complete(prompt, task=task, **kw)
        m = re.search(r"\{.*\}", raw, flags=re.S)
        try:
            return json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            return {}


def _mock(prompt: str, task: str) -> str:
    if task == "judge":
        return '{"correcta": true, "fiel": true, "motivo": "mock"}'
    if task in {"queries", "decompose"}:
        q = prompt.strip().splitlines()[-1][:80]
        return f"{q}\n{q} según el Estatuto\n{q} artículo"
    if task == "hyde":
        return "Según el artículo correspondiente del Estatuto de los Trabajadores, el trabajador tiene derecho a ello."
    if task == "agent":
        return '{"accion": "responder"}'
    if task == "questions":
        return '[{"pregunta": "¿Pregunta de prueba?", "respuesta": "Respuesta de prueba", "tipo": "simple"}]'
    m = re.search(r"<contexto>\s*(.+?)\s*</contexto>", prompt, flags=re.S)
    if m and m.group(1).strip():
        return m.group(1).strip().splitlines()[-1][:200]
    return "NO CONSTA"


_answer_llm: LLM | None = None
_judge_llm: LLM | None = None


def answer_llm() -> LLM:
    global _answer_llm
    if _answer_llm is None:
        _answer_llm = LLM(config.LLM_MODEL, config.LLM_BASE_URL, config.LLM_API_KEY)
    return _answer_llm


def judge_llm() -> LLM:
    global _judge_llm
    if _judge_llm is None:
        _judge_llm = LLM(config.JUDGE_MODEL, config.JUDGE_BASE_URL, config.JUDGE_API_KEY)
    return _judge_llm
