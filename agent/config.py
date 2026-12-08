from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name) or default)


def _i(name: str, default: int) -> int:
    return int(os.environ.get(name) or default)


def _provider() -> str:
    return (os.environ.get("LLM_PROVIDER") or "openai").strip().lower()


def _model() -> str:
    if _provider() == "bedrock":
        return os.environ.get("BEDROCK_MODEL") or "us.anthropic.claude-sonnet-4-6"
    return os.environ.get("MODEL_NAME") or "gpt-5.5"


def _calibration_file() -> str:
    if "CALIBRATION_FILE" in os.environ:
        return os.environ["CALIBRATION_FILE"]
    bundled = Path(__file__).parent / "calibration.json"
    return str(bundled) if bundled.exists() else ""


@dataclass
class Settings:
    # "openai": any OpenAI-compatible endpoint (gateway, LiteLLM proxy, or OpenAI itself).
    # "bedrock": Amazon Bedrock Converse, model from BEDROCK_MODEL instead of MODEL_NAME.
    llm_provider: str = field(default_factory=_provider)
    # Empty base URL means the OpenAI API (or OPENAI_BASE_URL) is called directly. OPENAI_API_KEY is only used
    # then, so an OpenAI key is never sent to a gateway.
    litellm_base_url: str = field(default_factory=lambda: os.environ.get("LITELLM_BASE_URL", ""))
    litellm_api_key: str = field(
        default_factory=lambda: os.environ.get("LITELLM_API_KEY")
        or ("" if os.environ.get("LITELLM_BASE_URL") else os.environ.get("OPENAI_API_KEY", ""))
    )
    model: str = field(default_factory=_model)

    # Bedrock auth, in order: AWS_BEARER_TOKEN_BEDROCK (read straight from the environment), a key minted from the
    # TR AI Platform token endpoint with ESSO_TOKEN, else the AWS credential chain (IAM role when deployed).
    bedrock_region: str = field(default_factory=lambda: os.environ.get("BEDROCK_REGION") or "us-east-1")
    aip_token_endpoint: str = field(default_factory=lambda: os.environ.get("AIP_TOKEN_ENDPOINT", ""))
    aip_workspace_id: str = field(default_factory=lambda: os.environ.get("AIP_WORKSPACE_ID", ""))
    aip_account: str = field(default_factory=lambda: os.environ.get("AIP_ACCOUNT", ""))
    esso_token: str = field(default_factory=lambda: os.environ.get("ESSO_TOKEN", ""))
    escalation_model: str = field(default_factory=lambda: os.environ.get("ESCALATION_MODEL", ""))
    embed_model: str = field(default_factory=lambda: os.environ.get("EMBED_MODEL", ""))
    taxonomy_uri: str = field(
        default_factory=lambda: os.environ.get("TAXONOMY_URI", "data/synthetic/taxonomy_a.json")
    )
    cache_dir: str = field(default_factory=lambda: os.environ.get("CACHE_DIR", ".cache"))
    # Curve from `evals.run_eval --fit-calibration`. Defaults to agent/calibration.json when present, so the curve
    # ships with the agent package; CALIBRATION_FILE= (empty) turns it off.
    calibration_file: str = field(default_factory=_calibration_file)
    # Editor decisions (JSONL from the editor console). Empty disables precedents. Never point this at gold
    # labels for the provisions being evaluated.
    editor_memory: str = field(default_factory=lambda: os.environ.get("EDITOR_MEMORY", ""))
    precedents: int = field(default_factory=lambda: _i("PRECEDENTS", 2))
    precedent_min_sim: float = field(default_factory=lambda: _f("PRECEDENT_MIN_SIM", 0.4))
    trace_content: bool = field(default_factory=lambda: os.environ.get("TRACE_CONTENT", "1") == "1")

    top_k: int = field(default_factory=lambda: _i("TOP_K", 30))
    siblings_per_hit: int = field(default_factory=lambda: _i("SIBLINGS_PER_HIT", 2))
    max_candidates: int = field(default_factory=lambda: _i("MAX_CANDIDATES", 45))
    # Extra shortlist slots for terms found through the top hits' vocabulary (0 turns feedback off).
    feedback_extra: int = field(default_factory=lambda: _i("FEEDBACK_EXTRA", 8))
    max_tags: int = field(default_factory=lambda: _i("MAX_TAGS", 5))
    # Editor console and reports: provisions whose tags are all at or above this go to bulk accept.
    auto_accept_threshold: float = field(default_factory=lambda: _f("AUTO_ACCEPT_THRESHOLD", 0.6))
    min_tag_confidence: float = field(default_factory=lambda: _f("MIN_TAG_CONFIDENCE", 0.35))
    abstain_below: float = field(default_factory=lambda: _f("ABSTAIN_BELOW", 0.45))
    escalate_below: float = field(default_factory=lambda: _f("ESCALATE_BELOW", 0.6))
    low_retrieval_cap: float = field(default_factory=lambda: _f("LOW_RETRIEVAL_CAP", 0.7))
    keep_tags_on_abstain: bool = field(default_factory=lambda: os.environ.get("KEEP_TAGS_ON_ABSTAIN", "0") == "1")
    conf_gamma: float = field(default_factory=lambda: _f("CONF_GAMMA", 1.0))
    prev_snippet_chars: int = field(default_factory=lambda: _i("PREV_SNIPPET_CHARS", 300))
    temperature: float = field(default_factory=lambda: _f("TEMPERATURE", 0.0))
    max_output_tokens: int = field(default_factory=lambda: _i("MAX_OUTPUT_TOKENS", 700))
    request_timeout: float = field(default_factory=lambda: _f("REQUEST_TIMEOUT", 60.0))

    price_in_per_1m: float = field(default_factory=lambda: _f("PRICE_IN_PER_1M", 0.15))
    price_out_per_1m: float = field(default_factory=lambda: _f("PRICE_OUT_PER_1M", 0.60))
    esc_price_in_per_1m: float = field(default_factory=lambda: _f("ESC_PRICE_IN_PER_1M", 2.5))
    esc_price_out_per_1m: float = field(default_factory=lambda: _f("ESC_PRICE_OUT_PER_1M", 10.0))
