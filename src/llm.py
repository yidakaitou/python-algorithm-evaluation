# -*- coding: utf-8 -*-
"""Backend-agnostic LLM client.

Supports:
  - Ollama (local, no API key)
  - DeepSeek (OpenAI-compatible API)

Both are called with a single ``ask()`` function so the evaluation code
does not depend on which backend is used.
"""
import json
import os
import time
import urllib.error
import urllib.request


class Client:
    def __init__(self, backend="ollama", model=None, api_key=None,
                 base_url=None, timeout=180):
        self.backend = backend
        self.timeout = timeout
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}))
        if backend == "ollama":
            self.model = model or "qwen2.5:7b-instruct-q4_K_M"
            self.base_url = base_url or "http://127.0.0.1:11434"
        elif backend == "deepseek":
            self.model = model or "deepseek-flash"
            self.base_url = base_url or "https://api.deepseek.com"
            self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
            if not self.api_key:
                raise RuntimeError(
                    "DEEPSEEK_API_KEY is required for the deepseek backend")
        else:
            raise ValueError(f"unknown backend: {backend}")

    def ask(self, prompt, max_tokens=200, temperature=0.0):
        if self.backend == "ollama":
            return self._ollama(prompt, max_tokens, temperature)
        return self._openai_compatible(prompt, max_tokens, temperature)

    # -- backends ---------------------------------------------------------
    def _ollama(self, prompt, max_tokens, temperature):
        body = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": max_tokens,
                        "temperature": temperature},
        }
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            self.base_url + "/api/generate", data=data,
            headers={"Content-Type": "application/json"})
        with self._opener.open(req, timeout=self.timeout) as r:
            return json.loads(r.read())["response"].strip()

    def _openai_compatible(self, prompt, max_tokens, temperature):
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=data,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        last = None
        for attempt in range(3):
            try:
                with self._opener.open(req, timeout=self.timeout) as r:
                    obj = json.loads(r.read())
                return obj["choices"][0]["message"]["content"].strip()
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}"
                if e.code in (429, 500, 502, 503):
                    time.sleep(2 * (attempt + 1))
                    continue
                raise RuntimeError(last)
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
                time.sleep(1)
        raise RuntimeError(last)
