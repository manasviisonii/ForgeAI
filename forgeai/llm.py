"""Local LLM access via Ollama. Never pretends: if Ollama or the model is missing,
`get_llm` returns (None, reason) and every stage records that it used the deterministic
fallback."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import requests
from pydantic import BaseModel, ValidationError

DEFAULT_MODEL = os.environ.get("FORGEAI_MODEL", "qwen2.5:3b")
PROMPT_DIR = Path(os.environ.get("FORGEAI_PROMPTS", Path(__file__).resolve().parent.parent / "prompts"))


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")


class LLMError(RuntimeError):
    pass


class OllamaLLM:
    def __init__(self, model: str = DEFAULT_MODEL, host: str | None = None, timeout: int = 180):
        self.model = model
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.timeout = timeout
        self.calls = 0

    def available(self) -> tuple[bool, str]:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=3)
            r.raise_for_status()
            names = [m.get("name", "") for m in r.json().get("models", [])]
            if not any(n == self.model or n.split(":")[0] == self.model.split(":")[0] and ":" not in self.model for n in names):
                return False, f"Ollama is running but model '{self.model}' is not pulled (have: {names or 'none'}). Run: ollama pull {self.model}"
            return True, f"Ollama model '{self.model}' available at {self.host}"
        except Exception as exc:
            return False, f"Ollama not reachable at {self.host} ({type(exc).__name__})"

    def chat(self, system: str, user: str, temperature: float = 0.0, json_mode: bool = False,
             seed: int = 7, num_predict: int = 700) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": temperature, "seed": seed, "num_predict": num_predict},
        }
        if json_mode:
            payload["format"] = "json"
        try:
            r = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
            r.raise_for_status()
            self.calls += 1
            return r.json()["message"]["content"]
        except Exception as exc:
            raise LLMError(f"LLM call failed: {exc}") from exc

    def chat_json(self, system: str, user: str, model_cls: type[BaseModel], retries: int = 2,
                  temperature: float = 0.0, seed: int = 7) -> BaseModel:
        """JSON-mode call validated against a pydantic schema; bounded retries with a
        corrective message. Raises LLMError after `retries`+1 failed attempts."""
        msg = user
        last = ""
        for attempt in range(retries + 1):
            raw = self.chat(system, msg, temperature=temperature, json_mode=True, seed=seed + attempt)
            cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
            try:
                return model_cls.model_validate(json.loads(cleaned))
            except (json.JSONDecodeError, ValidationError) as exc:
                last = str(exc)[:300]
                msg = (user + "\n\nYour previous reply was invalid (" + last +
                       "). Reply with ONLY one JSON object that matches the schema exactly.")
        raise LLMError(f"model returned invalid JSON after {retries + 1} attempts: {last}")


def get_llm(model: str | None = None, enabled: bool = True) -> tuple[OllamaLLM | None, str]:
    if not enabled:
        return None, "LLM disabled by user (--no-llm): deterministic fallback in use"
    llm = OllamaLLM(model or DEFAULT_MODEL)
    ok, msg = llm.available()
    return (llm, msg) if ok else (None, msg + " -> deterministic fallback in use")
