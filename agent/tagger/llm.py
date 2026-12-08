"""Model clients. LLM_PROVIDER=openai: an OpenAI-compatible endpoint (LITELLM_BASE_URL, else the OpenAI API).
LLM_PROVIDER=bedrock: Amazon Bedrock Converse. Every model call in this project goes through here."""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import numpy as np

from ..config import Settings


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    embed_tokens: int = 0

    def add(self, o: "Usage") -> None:
        self.prompt_tokens += o.prompt_tokens
        self.completion_tokens += o.completion_tokens
        self.cost_usd += o.cost_usd
        self.calls += o.calls
        self.embed_tokens += o.embed_tokens

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return {"llm_calls": self.calls, "input_tokens": self.prompt_tokens, "output_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens, "cost_usd": round(self.cost_usd, 6)}


@dataclass
class ChatResult:
    text: str
    usage: Usage
    model: str


class LLM(Protocol):
    def chat_json(self, model: str, system: str, user: str, max_tokens: int, temperature: float) -> ChatResult: ...

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def _price(s: Settings, model: str, pt: int, ct: int) -> float:
    if s.escalation_model and model == s.escalation_model:
        return pt * s.esc_price_in_per_1m / 1e6 + ct * s.esc_price_out_per_1m / 1e6
    return pt * s.price_in_per_1m / 1e6 + ct * s.price_out_per_1m / 1e6


def make_llm(settings: Settings) -> "LLM":
    if settings.llm_provider == "bedrock":
        return BedrockClient(settings)
    if settings.llm_provider != "openai":
        raise ValueError(f"LLM_PROVIDER must be 'openai' or 'bedrock', got {settings.llm_provider!r}")
    return LiteLLMClient(settings)


@dataclass
class LiteLLMClient:
    settings: Settings
    _client: Any = field(default=None, repr=False)
    _unsupported: set[str] = field(default_factory=set, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _c(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                base_url=self.settings.litellm_base_url or None,
                api_key=self.settings.litellm_api_key or "missing",
                timeout=self.settings.request_timeout,
                max_retries=2,
            )
        return self._client

    def _price(self, model: str, pt: int, ct: int) -> float:
        return _price(self.settings, model, pt, ct)

    def chat_json(self, model: str, system: str, user: str, max_tokens: int, temperature: float) -> ChatResult:
        kwargs: dict[str, Any] = dict(
            model=model, temperature=temperature, max_completion_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object"},
        )
        with self._lock:
            for p in self._unsupported:
                kwargs.pop(p, None)
        while True:
            try:
                raw = self._c().chat.completions.with_raw_response.create(**kwargs)
                break
            except Exception as e:  # some models reject temperature or response_format; drop it and retry
                msg = str(e).lower()
                bad = next((p for p in ("response_format", "temperature") if p in kwargs and p in msg), None)
                if bad is None:
                    raise
                with self._lock:
                    self._unsupported.add(bad)
                kwargs.pop(bad)
        resp = raw.parse()
        u = resp.usage
        pt, ct = (u.prompt_tokens, u.completion_tokens) if u else (0, 0)
        hdr = raw.headers.get("x-litellm-response-cost")
        try:
            cost = float(hdr) if hdr is not None else self._price(model, pt, ct)
        except ValueError:
            cost = self._price(model, pt, ct)
        text = resp.choices[0].message.content or ""
        return ChatResult(text, Usage(pt, ct, cost, 1), model)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out: list[list[float]] = []
        texts = list(texts)
        for i in range(0, len(texts), 128):
            r = self._c().embeddings.create(model=self.settings.embed_model, input=texts[i : i + 128])
            out.extend(d.embedding for d in r.data)
        return np.asarray(out, dtype=np.float32)


_KEY_FIELDS = ("token", "bedrock_token", "bedrockToken", "api_key", "apiKey", "bearer_token", "bearerToken",
               "access_token", "accessToken", "AWS_BEARER_TOKEN_BEDROCK")


@dataclass
class BedrockClient:
    """Amazon Bedrock Converse. With a short-term API key the REST endpoint is called with a bearer token;
    without one, boto3 signs with the AWS credential chain (the runtime's IAM role when deployed)."""

    settings: Settings
    _boto: Any = field(default=None, repr=False)
    _key: str = field(default="", repr=False)
    _key_expires: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _api_key(self) -> str:
        env = os.environ.get("AWS_BEARER_TOKEN_BEDROCK", "").strip()
        if env:
            return env
        s = self.settings
        if not s.aip_token_endpoint:
            return ""
        with self._lock:
            if self._key and time.time() < self._key_expires:
                return self._key
            if not s.esso_token:
                raise RuntimeError("AIP_TOKEN_ENDPOINT is set but ESSO_TOKEN is empty; cannot mint a Bedrock API key.")
            payload = {"account": s.aip_account, "region": s.bedrock_region}
            if s.aip_workspace_id:
                payload["workspace_id"] = s.aip_workspace_id
            status, body = _post_json(s.aip_token_endpoint, payload, s.esso_token, s.request_timeout)
            if status >= 400:
                raise RuntimeError(f"AI Platform token endpoint returned {status}: {body[:300]}")
            obj = json.loads(body)
            key = next((obj[k] for k in _KEY_FIELDS if isinstance(obj.get(k), str) and obj[k]), "")
            if not key:
                raise RuntimeError(f"Token endpoint returned no known key field; fields were: {', '.join(obj)}")
            expires_in = obj.get("expires_in")
            # renew a minute early so an expiring key is never sent to Bedrock
            ttl = float(expires_in) - 60 if isinstance(expires_in, (int, float)) and expires_in > 120 else 55 * 60
            self._key, self._key_expires = key, time.time() + ttl
            return key

    def chat_json(self, model: str, system: str, user: str, max_tokens: int, temperature: float) -> ChatResult:
        body = {
            "system": [{"text": system}],
            "messages": [{"role": "user", "content": [{"text": user}]}],
            "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature},
        }
        key = self._api_key()
        if key:
            url = (f"https://bedrock-runtime.{self.settings.bedrock_region}.amazonaws.com"
                   f"/model/{urllib.parse.quote(model, safe='')}/converse")
            status, raw = _post_json(url, body, key, self.settings.request_timeout)
            if status >= 400:
                raise RuntimeError(f"Bedrock returned {status} for model {model}: {raw[:300]}")
            resp = json.loads(raw)
        else:
            resp = self._client().converse(modelId=model, **body)
        blocks = (resp.get("output") or {}).get("message", {}).get("content") or []
        text = "".join(b.get("text", "") for b in blocks)
        u = resp.get("usage") or {}
        pt, ct = int(u.get("inputTokens", 0)), int(u.get("outputTokens", 0))
        return ChatResult(text, Usage(pt, ct, _price(self.settings, model, pt, ct), 1), model)

    def _client(self) -> Any:
        if self._boto is None:
            import boto3
            from botocore.config import Config

            self._boto = boto3.client("bedrock-runtime", region_name=self.settings.bedrock_region,
                                      config=Config(read_timeout=self.settings.request_timeout,
                                                    retries={"max_attempts": 3}))
        return self._boto

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError("EMBED_MODEL is not supported with LLM_PROVIDER=bedrock; leave it empty.")


def _post_json(url: str, payload: dict[str, Any], bearer: str, timeout: float) -> tuple[int, str]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST", headers={
        "content-type": "application/json", "accept": "application/json", "authorization": f"Bearer {bearer}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")


class CachingLLM:
    """Disk cache for chat calls (dev only): makes threshold sweeps and re-runs free."""

    def __init__(self, inner: LLM, path: str = ".cache/llm_cache.jsonl"):
        import json
        from pathlib import Path

        self.inner = inner
        self.path = Path(path)
        self._lock = threading.Lock()
        self._mem: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    d = json.loads(line)
                    self._mem[d["k"]] = d
        self.hits = 0

    def chat_json(self, model: str, system: str, user: str, max_tokens: int, temperature: float) -> ChatResult:
        import hashlib
        import json

        k = hashlib.sha256(json.dumps([model, system, user, max_tokens, temperature]).encode()).hexdigest()
        with self._lock:
            d = self._mem.get(k)
        if d:
            self.hits += 1
            u = d["usage"]
            return ChatResult(d["text"], Usage(u["p"], u["c"], u["cost"], 1), model)
        r = self.inner.chat_json(model, system, user, max_tokens, temperature)
        rec = {"k": k, "text": r.text, "usage": {"p": r.usage.prompt_tokens, "c": r.usage.completion_tokens, "cost": r.usage.cost_usd}}
        with self._lock:
            self._mem[k] = rec
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        return r

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return self.inner.embed(texts)
