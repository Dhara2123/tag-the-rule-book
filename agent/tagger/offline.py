"""Deterministic stand-in for the LLM so the pipeline, evals and tests run with no API key.

It reads only what a real model would see (the prompt) and picks candidates by lexical overlap. It is a
plumbing/regression aid, not a quality proxy for a real model.
"""
from __future__ import annotations

import json
import re
from typing import Sequence

import numpy as np

from ..taxonomy.text import tokens
from .llm import ChatResult, Usage


class HeuristicLLM:
    def __init__(self, min_overlap: float = 0.34, max_tags: int = 2):
        self.min_overlap = min_overlap
        self.max_tags = max_tags

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        dim = 256
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in tokens(t):
                out[i, hash(w) % dim] += 1.0
        return out

    def chat_json(self, model: str, system: str, user: str, max_tokens: int, temperature: float) -> ChatResult:
        text = user.split("PROVISION TEXT:\n", 1)[1].split("\n\nSHORTLIST", 1)[0]
        cand_block = user.split("SHORTLIST (ID | label | parent path | definition):\n", 1)[1]
        clauses = [c.strip() for c in re.split(r"(?<=[.;])\s+|,\s+(?=and\b)", text) if len(c.strip()) > 8]
        scored = []
        for line in cand_block.splitlines():
            parts = [p.strip() for p in line.split(" | ")]
            tid, label = parts[0], parts[1]
            defn = " ".join(p for p in parts[2:] if not p.startswith("under:"))
            ct = set(tokens(label)) | set(tokens(defn))
            lt = set(tokens(label))
            best, best_s = None, 0.0
            for cl in clauses or [text]:
                ctoks = set(tokens(cl))
                s = len(lt & ctoks) / max(len(lt), 1) * 0.7 + len(ct & ctoks) / max(len(ct), 1) * 0.3
                if s > best_s:
                    best, best_s = cl, s
            if best and best_s >= self.min_overlap:
                scored.append((best_s, tid, best))
        scored.sort(reverse=True)
        tags = [{"term_id": t, "confidence": round(min(0.95, 0.4 + s), 2), "evidence": ev} for s, t, ev in scored[: self.max_tags]]
        obj = {"tags": tags, "new_terms": [],
               "abstain": {"abstained": not tags, "reason": "" if tags else "No candidate matched the provision."}}
        out = json.dumps(obj)
        pt, ct = (len(system) + len(user)) // 4, len(out) // 4
        return ChatResult(out, Usage(prompt_tokens=pt, completion_tokens=ct, cost_usd=pt * 0.15e-6 + ct * 0.6e-6, calls=1), model)
