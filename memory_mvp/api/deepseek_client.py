from __future__ import annotations

import json
import http.client
import os
import random
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class LLMResponse:
    answer: str
    latency_ms: float
    raw_response: dict


class DeepSeekClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        provider: Optional[str] = None,
        max_retries: int = 4,
        retry_base_delay: float = 0.8,
        request_timeout: float = 90.0,
        thinking: str = "disabled",
        reasoning_effort: Optional[str] = None,
    ) -> None:
        _load_local_env()
        self.model = model or os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
        self.provider = (provider or _infer_provider(self.model)).lower()
        if self.provider == "dashscope":
            self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
            self.base_url = base_url or os.getenv(
                "DASHSCOPE_BASE_URL",
                "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
            )
        elif self.provider == "deepseek":
            self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
            self.base_url = base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/chat/completions")
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
        self.max_retries = max(0, int(max_retries))
        self.retry_base_delay = max(0.0, float(retry_base_delay))
        self.request_timeout = max(1.0, float(request_timeout))
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort
        if not self.api_key:
            env_name = "DASHSCOPE_API_KEY" if self.provider == "dashscope" else "DEEPSEEK_API_KEY"
            raise ValueError(f"{env_name} is required unless --mock is used.")

    def chat(self, prompt: str, temperature: float = 0.0, max_tokens: int = 64) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.thinking:
            payload["thinking"] = {"type": self.thinking}
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.provider == "dashscope":
            # Qwen3.x models can emit hidden thinking tokens unless this is set at
            # the top level in DashScope's OpenAI-compatible endpoint.
            payload["enable_thinking"] = self.thinking == "enabled"
            payload.pop("thinking", None)
            payload.pop("reasoning_effort", None)
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        retriable_http_codes = {408, 409, 425, 429, 500, 502, 503, 504}
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.request_timeout) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                latency_ms = (time.perf_counter() - start) * 1000.0
                try:
                    text = raw["choices"][0]["message"]["content"].strip()
                except (KeyError, IndexError, TypeError) as e:
                    raise RuntimeError(f"Unexpected {self.provider} response: {raw}") from e
                return LLMResponse(answer=text, latency_ms=latency_ms, raw_response=raw)
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="ignore")
                last_err = RuntimeError(f"{self.provider} HTTPError {e.code}: {detail}")
                if e.code not in retriable_http_codes or attempt >= self.max_retries:
                    raise last_err from e
            except (
                urllib.error.URLError,
                TimeoutError,
                ssl.SSLError,
                http.client.IncompleteRead,
                http.client.RemoteDisconnected,
                ConnectionError,
                OSError,
            ) as e:
                reason = getattr(e, "reason", str(e))
                last_err = RuntimeError(f"{self.provider} URLError: {reason}")
                if attempt >= self.max_retries:
                    raise last_err from e

            # Exponential backoff + jitter
            sleep_s = self.retry_base_delay * (2**attempt) + random.uniform(0, 0.2)
            time.sleep(sleep_s)

        assert last_err is not None
        raise last_err


def _infer_provider(model: str) -> str:
    model_l = model.lower()
    if model_l.startswith("qwen") or model_l.startswith("qwq"):
        return "dashscope"
    return "deepseek"


def _load_local_env() -> None:
    env_path = Path(__file__).resolve().parents[1] / ".env.local"
    if not env_path.exists():
        return
    with env_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


LLMClient = DeepSeekClient
