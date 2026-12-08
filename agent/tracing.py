"""Thin span helper: real OpenTelemetry spans when available (AgentCore Observability / ADOT), no-op otherwise."""
from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any, Iterator

try:
    from opentelemetry import trace as _trace

    _tracer = _trace.get_tracer("tag-the-rulebook")
except Exception:  # pragma: no cover
    _tracer = None


class _NoSpan:
    def set_attribute(self, *_a: Any, **_k: Any) -> None:
        pass


@contextmanager
def span(name: str, **attrs: Any) -> Iterator[Any]:
    if _tracer is None:
        yield _NoSpan()
        return
    with _tracer.start_as_current_span(name) as sp:
        for k, v in attrs.items():
            _set(sp, k, v)
        yield sp


def _set(sp: Any, k: str, v: Any) -> None:
    try:
        if isinstance(v, (str, bool, int, float)):
            sp.set_attribute(k, v)
        elif isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v):
            sp.set_attribute(k, list(v)[:200])
        elif v is not None:
            sp.set_attribute(k, str(v)[:1000])
    except Exception:
        pass


def set_attrs(sp: Any, **attrs: Any) -> None:
    for k, v in attrs.items():
        _set(sp, k, v)


def tool_span(tool: str, arguments: dict[str, Any] | None = None):
    """A pipeline step recorded as an OpenTelemetry GenAI tool call, so trace evaluators can score each step."""
    return span(f"execute_tool {tool}", **{
        "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": tool, "gen_ai.tool.type": "function",
        "gen_ai.tool.call.arguments": json.dumps(arguments or {}, ensure_ascii=False)[:4000]})


def set_tool_result(sp: Any, result: Any) -> None:
    _set(sp, "gen_ai.tool.call.result", json.dumps(result, ensure_ascii=False, default=str)[:4000])
