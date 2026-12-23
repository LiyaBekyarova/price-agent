"""Small client for a local Ollama model (free, runs on your computer).

Install Ollama from https://ollama.com, then:  ollama pull qwen2.5:7b
If Ollama is not running, every call returns None and the agent falls back
to rule-based logic, so the project still works without an LLM.
"""
from __future__ import annotations

import json

import requests


class LocalLLM:
    def __init__(self, model: str = "qwen2.5:7b", host: str = "http://localhost:11434",
                 timeout: int = 120, enabled: bool = True):
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        self.enabled = enabled and self._is_up()

    def _is_up(self) -> bool:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=2)
            r.raise_for_status()
            names = {m.get("name", "") for m in r.json().get("models", [])}
        except (requests.RequestException, ValueError):
            return False
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        if wanted in names:
            return True
        print(f"[llm] model '{self.model}' is not installed in Ollama "
              f"(run: ollama pull {self.model}) - continuing without LLM")
        return False

    def ask_json(self, system: str, user: str) -> dict | list | None:
        """Ask the model and force a JSON answer. Returns None on any failure."""
        if not self.enabled:
            return None
        try:
            r = requests.post(f"{self.host}/api/chat", timeout=self.timeout, json={
                "model": self.model,
                "format": "json",
                "stream": False,
                "options": {"temperature": 0},
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
            })
            r.raise_for_status()
            return json.loads(r.json()["message"]["content"])
        except (requests.RequestException, KeyError, json.JSONDecodeError):
            return None

    def ask_text(self, system: str, user: str) -> str | None:
        if not self.enabled:
            return None
        try:
            r = requests.post(f"{self.host}/api/chat", timeout=self.timeout, json={
                "model": self.model, "stream": False, "options": {"temperature": 0.3},
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
            })
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
        except (requests.RequestException, KeyError):
            return None
