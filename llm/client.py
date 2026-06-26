"""
LLM client with auto-detection of local providers.
Priority: Ollama → LM Studio → error with clear message.
"""

import json
import logging
import urllib.request
import urllib.error
from typing import Optional

import httpx

from config import settings

log = logging.getLogger(__name__)

# Ranked preference for model selection (best first)
_MODEL_RANK = [
    "qwen2.5:72b", "llama3.3:70b", "mixtral:8x22b", "command-r-plus",
    "qwen2.5:32b", "llama3.1:70b", "deepseek-r1:32b", "mixtral:8x7b",
    "qwen2.5:14b", "llama3.1:8b", "qwen2.5-coder:7b", "mistral-nemo",
    "deepseek-r1:7b", "llama3:8b", "gemma2:9b", "qwen2.5:7b",
    "mistral", "gemma2:2b", "phi3", "phi",
]


def _rank_model(name: str) -> int:
    name_lower = name.lower()
    for i, pref in enumerate(_MODEL_RANK):
        if pref in name_lower:
            return i
    return len(_MODEL_RANK)


class OllamaClient:
    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip('/')
        self.model    = model
        log.info(f"OllamaClient ready  model={model}  url={base_url}")

    async def generate(self, system: str, user: str,
                       timeout: int = 120) -> str:
        payload = json.dumps({
            "model": self.model,
            "prompt": f"<s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{user} [/INST]",
            "stream": False,
            "options": {"num_predict": 2048, "temperature": 0.4},
        }).encode()

        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(
                f"{self.base_url}/api/generate",
                content=payload,
                headers={"Content-Type": "application/json"},
            )
            r.raise_for_status()
            return r.json()["response"].strip()


class LMStudioClient:
    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip('/')
        self.model    = model
        log.info(f"LMStudioClient ready  model={model}  url={base_url}")

    async def generate(self, system: str, user: str,
                       timeout: int = 120) -> str:
        payload = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            "temperature": 0.4,
            "max_tokens": 2048,
        }).encode()

        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(
                f"{self.base_url}/v1/chat/completions",
                content=payload,
                headers={"Content-Type": "application/json"},
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()


def _probe_ollama(url: str) -> Optional[str]:
    """Return best available Ollama model name, or None."""
    try:
        req = urllib.request.Request(f"{url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=4) as r:
            data   = json.loads(r.read())
            models = [m["name"] for m in data.get("models", [])]
            if not models:
                return None
            ranked = sorted(models, key=_rank_model)
            log.info(f"Ollama models found: {models}  →  selecting '{ranked[0]}'")
            return ranked[0]
    except Exception as e:
        log.debug(f"Ollama probe failed: {e}")
        return None


def _probe_lmstudio(url: str) -> Optional[str]:
    """Return first available LM Studio model name, or None."""
    if not url:
        return None
    try:
        req = urllib.request.Request(f"{url}/v1/models", method="GET")
        with urllib.request.urlopen(req, timeout=4) as r:
            data   = json.loads(r.read())
            models = data.get("data", [])
            if models:
                name = models[0]["id"]
                log.info(f"LM Studio model found: {name}")
                return name
    except Exception as e:
        log.debug(f"LM Studio probe failed: {e}")
    return None


def build_llm_client():
    """
    Auto-detect and return the best available LLM client.
    Checks Ollama first, then LM Studio.
    Raises RuntimeError if no provider is available.
    """
    # ── Ollama ────────────────────────────────────────────────────────────────
    ollama_url = settings.OLLAMA_URL
    forced_model = settings.OLLAMA_MODEL.strip()

    if forced_model:
        log.info(f"Using configured Ollama model: {forced_model}")
        return OllamaClient(ollama_url, forced_model)

    best = _probe_ollama(ollama_url)
    if best:
        return OllamaClient(ollama_url, best)

    # ── LM Studio ─────────────────────────────────────────────────────────────
    lms_url   = settings.LMSTUDIO_URL
    lms_model = _probe_lmstudio(lms_url)
    if lms_model:
        return LMStudioClient(lms_url, lms_model)

    raise RuntimeError(
        "No local LLM provider found.\n"
        "• Start Ollama:    ollama serve\n"
        "• Or set LMSTUDIO_URL in .env and start LM Studio."
    )
