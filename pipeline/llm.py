"""Minimal DeepSeek (OpenAI-compatible) chat client. The pipeline uses it for the balance check that resumes a
paused seed (pipeline/cc/rerun.py); the model stages themselves run in Claude Code (pipeline/cc/executor.py).

- Retries with backoff on 429 and 5xx errors and on network errors.
- HTTP 402 (out of balance) raises `OutOfBalance`. Callers must PAUSE and resume later.
  It is never recorded as a task failure.
- Every call appends one JSON line (model, usage, latency, estimated cost) to the call log.
  The authoritative cost is the balance difference, see `balance_cny()`.
"""
from __future__ import annotations

import http.client
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.deepseek.com"
MODELS = {"flash": "deepseek-flash", "pro": "deepseek-v4-pro"}
# USD per 1M tokens: (cache hit input, cache miss input, output). OFF-PEAK rates, verified 2026-11-25 at
# https://api-docs.deepseek.com/quick_start/pricing. Peak rates (Mon-Fri 01-04 and 06-10 UTC) are 2x and
# are not applied here; see docs/pricing.md. Use only for rough per-call estimates.
PRICE = {"deepseek-flash": (0.003, 0.15, 0.6), "deepseek-v4-pro": (0.022, 0.66, 1.98)}


class OutOfBalance(RuntimeError):
    """HTTP 402. Pause the whole queue; do not mark the task failed."""


class LLMError(RuntimeError):
    pass


def _load_key(env_path: str | os.PathLike = ".env") -> str:
    if os.environ.get("DEEPSEEK_API_KEY"):
        return os.environ["DEEPSEEK_API_KEY"]
    for line in Path(env_path).read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:]
        if line.startswith("DEEPSEEK_API_KEY="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise LLMError("DEEPSEEK_API_KEY not found")


class Client:
    def __init__(self, call_log: str | os.PathLike, env_path: str | os.PathLike = ".env", timeout: float = 600):
        self._key = _load_key(env_path)
        self._timeout = timeout
        self._log_path = Path(call_log)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(
            API + path, data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
        )
        return json.load(urllib.request.urlopen(req, timeout=self._timeout))

    def chat(self, model: str, messages: list, tools: list | None = None, max_tokens: int = 16384,
             tag: str = "", max_retries: int = 6, **extra) -> dict:
        model = MODELS.get(model, model)
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, **extra}
        if tools:
            body["tools"] = tools
        delay = 5.0
        for attempt in range(max_retries + 1):
            t0 = time.time()
            try:
                resp = self._post("/chat/completions", body)
                self._log(model, tag, resp.get("usage", {}), time.time() - t0, resp["choices"][0].get("finish_reason"))
                return resp
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                if e.code == 402:
                    raise OutOfBalance(detail) from e
                if e.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                    time.sleep(delay); delay = min(delay * 2, 120); continue
                raise LLMError(f"HTTP {e.code}: {detail}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as e:
                if attempt < max_retries:
                    time.sleep(delay); delay = min(delay * 2, 120); continue
                raise LLMError(f"network: {e}") from e
        raise LLMError("unreachable")

    def _log(self, model: str, tag: str, usage: dict, latency: float, finish: str | None) -> None:
        hit = usage.get("prompt_cache_hit_tokens", 0)
        miss = usage.get("prompt_cache_miss_tokens", usage.get("prompt_tokens", 0) - hit)
        out = usage.get("completion_tokens", 0)
        p = PRICE.get(model, (0, 0, 0))
        est = (hit * p[0] + miss * p[1] + out * p[2]) / 1e6
        rec = {"ts": time.time(), "model": model, "tag": tag, "hit": hit, "miss": miss, "out": out,
               "est_usd": round(est, 6), "latency_s": round(latency, 2), "finish": finish}
        with self._lock, self._log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def balance_cny(self) -> float:
        req = urllib.request.Request(API + "/user/balance", headers={"Authorization": f"Bearer {self._key}"})
        d = json.load(urllib.request.urlopen(req, timeout=30))
        return sum(float(b["total_balance"]) for b in d["balance_infos"] if b["currency"] == "CNY")
