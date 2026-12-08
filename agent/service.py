"""Transport-independent request handling: payload in, strict reply dict out. One call is one provision."""
from __future__ import annotations

import json
import threading
from collections import OrderedDict
from typing import Any

from pydantic import ValidationError

from .config import Settings
from .schema import ProvisionRequest, ProvisionResult
from .tagger.llm import LLM, Usage
from .tagger.pipeline import Outcome, Tagger
from .taxonomy.text import tokens
from .tracing import set_attrs, span

MAX_SESSIONS = 512


class SessionState:
    """Per-document memory (one document is one session): previous provision and canonical new-term labels."""

    def __init__(self) -> None:
        self.last_text = ""
        self.new_terms: list[tuple[str, str, set[str]]] = []  # parent_id, label, tokens


class Service:
    def __init__(self, settings: Settings | None = None, llm: LLM | None = None):
        self.tagger = Tagger(settings, llm)
        self._sessions: "OrderedDict[str, SessionState]" = OrderedDict()
        self._lock = threading.Lock()

    def _session(self, sid: str) -> SessionState:
        with self._lock:
            st = self._sessions.pop(sid, None) or SessionState()
            self._sessions[sid] = st
            while len(self._sessions) > MAX_SESSIONS:
                self._sessions.popitem(last=False)
            return st

    @staticmethod
    def coerce_payload(payload: Any) -> dict[str, Any]:
        if isinstance(payload, (bytes, str)):
            payload = json.loads(payload)
        if not isinstance(payload, dict):
            raise ValueError("payload must be a JSON object")
        for k in ("provision", "input", "prompt"):
            inner = payload.get(k)
            if isinstance(inner, str):
                try:
                    inner = json.loads(inner)
                except ValueError:
                    inner = {"text": inner}
            if isinstance(inner, dict):
                return {**{kk: vv for kk, vv in payload.items() if kk != k}, **inner}
        if "text" not in payload and "provision_text" in payload:
            payload = {**payload, "text": payload["provision_text"]}
        return payload

    def _canonical_new_terms(self, st: SessionState, res: ProvisionResult) -> None:
        mem = self.tagger.memory
        for n in res.new_terms:
            approved = mem.approved_label(n.parent_id, n.label) if mem else None
            if approved:
                n.label = approved
            tk = set(tokens(n.label))
            for parent, label, ltk in st.new_terms:
                if parent == n.parent_id and tk and len(tk & ltk) / len(tk | ltk) >= 0.8:
                    n.label = label
                    break
            else:
                st.new_terms.append((n.parent_id, n.label, tk))

    def handle(self, payload: Any, session_id: str | None = None) -> dict[str, Any]:
        return self.handle_with_usage(payload, session_id)[0]

    def handle_with_usage(self, payload: Any, session_id: str | None = None) -> tuple[dict[str, Any], Usage]:
        pid = "unknown"
        usage = Usage()
        try:
            data = self.coerce_payload(payload)
            pid = str(data.get("provision_id", "unknown"))
            req = ProvisionRequest(**data)
            sid = session_id or req.doc_id or "default"
            st = self._session(sid)
            if not req.previous_provision and st.last_text:
                req.previous_provision = st.last_text
            with span("invoke_agent tag-the-rulebook", **{
                "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "tag-the-rulebook",
                "session.id": sid, "provision_id": req.provision_id,
            }) as sp:
                outcome: Outcome = self.tagger.tag(req)
                usage = outcome.usage
                self._canonical_new_terms(st, outcome.result)
                set_attrs(sp, tags=len(outcome.result.tags), abstained=outcome.result.abstain.abstained,
                          cost_usd=usage.cost_usd, model=outcome.meta.get("model", ""), **{
                              "gen_ai.usage.input_tokens": usage.prompt_tokens,
                              "gen_ai.usage.output_tokens": usage.completion_tokens})
                if self.tagger.s.trace_content:
                    set_attrs(sp, **{"gen_ai.input.messages": req.model_dump_json(),
                                     "gen_ai.output.messages": outcome.result.model_dump_json()})
            st.last_text = req.text
            return outcome.result.model_dump(), usage
        except (ValidationError, ValueError, TypeError) as e:
            return ProvisionResult.abstained(pid, f"Invalid request: {str(e)[:160]}").model_dump(), usage
        except Exception:
            return ProvisionResult.abstained(pid, "Internal error; routed to editor.").model_dump(), usage
