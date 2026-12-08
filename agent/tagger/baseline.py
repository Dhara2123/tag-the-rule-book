"""Naive reference agent: dumps (a slice of) the whole taxonomy into the prompt. Used as the cost/accuracy yardstick."""
from __future__ import annotations

import time
from typing import Any

from ..config import Settings
from ..schema import ProvisionRequest, ProvisionResult
from ..taxonomy.index import Candidate
from .llm import LLM, Usage
from .pipeline import Outcome, Tagger
from .prompt import SYSTEM, render_candidates
from .validate import parse_json, validate


class BaselineTagger(Tagger):
    def __init__(self, settings: Settings | None = None, llm: LLM | None = None, max_terms: int = 600):
        super().__init__(settings, llm)
        self.max_terms = max_terms

    def tag(self, req: ProvisionRequest, taxonomy_uri: str | None = None) -> Outcome:
        usage = Usage()
        try:
            tax, _ = self.get_index(taxonomy_uri)
            cands = [Candidate(tid, 0.0, i, 1.0, "hit") for i, tid in enumerate(list(tax.terms)[: self.max_terms])]
            user = (
                f"HEADING PATH: {' > '.join(req.heading_path)}\nPREVIOUS PROVISION (context only): {req.previous_provision}\n\n"
                f"PROVISION TEXT:\n{req.text}\n\nSHORTLIST (ID | label | parent path | definition):\n{render_candidates(tax, cands, 400)}"
            )
            res = self.llm.chat_json(self.s.model, SYSTEM, user, self.s.max_output_tokens, self.s.temperature)
            usage.add(res.usage)
            result, info = validate(parse_json(res.text), req.provision_id, req.text, tax, cands, self.s)
            return Outcome(result, usage, {"model": self.s.model, "info": info})
        except Exception as e:
            return Outcome(ProvisionResult.abstained(req.provision_id, "Internal error."), usage, {"error": str(e)})
