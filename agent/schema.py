from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ProvisionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    provision_id: str = "unknown"
    text: str
    heading_path: list[str] = Field(default_factory=list)
    previous_provision: str = ""
    doc_id: str | None = None

    @field_validator("heading_path", mode="before")
    @classmethod
    def _coerce_path(cls, v: Any) -> Any:
        if v is None:
            return []
        if isinstance(v, str):
            for sep in (" > ", " / ", " | ", ">", "/"):
                if sep in v:
                    return [p.strip() for p in v.split(sep) if p.strip()]
            return [v] if v.strip() else []
        return v

    @field_validator("previous_provision", mode="before")
    @classmethod
    def _coerce_prev(cls, v: Any) -> Any:
        if v is None:
            return ""
        if isinstance(v, dict):
            return str(v.get("text", ""))
        return v


class Tag(BaseModel):
    model_config = ConfigDict(extra="forbid")

    term_id: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str


class NewTerm(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    parent_id: str
    rationale: str
    evidence: str


class Abstain(BaseModel):
    model_config = ConfigDict(extra="forbid")

    abstained: bool
    reason: str = ""


class ProvisionResult(BaseModel):
    """Strict reply: exactly these keys and nothing else."""

    model_config = ConfigDict(extra="forbid")

    provision_id: str
    tags: list[Tag] = Field(default_factory=list)
    new_terms: list[NewTerm] = Field(default_factory=list)
    abstain: Abstain = Field(default_factory=lambda: Abstain(abstained=False, reason=""))

    @classmethod
    def abstained(cls, provision_id: str, reason: str) -> "ProvisionResult":
        return cls(provision_id=provision_id, abstain=Abstain(abstained=True, reason=reason))
