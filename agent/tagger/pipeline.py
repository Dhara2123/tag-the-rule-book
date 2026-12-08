from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from ..config import Settings
from ..memory import EditorMemory, Precedent, get_memory, render_precedents
from ..schema import ProvisionRequest, ProvisionResult
from ..taxonomy.index import Candidate, Query, TaxonomyIndex
from ..taxonomy.loader import load_taxonomy
from ..taxonomy.models import Taxonomy
from ..taxonomy.text import surface_map, tokens
from ..tracing import set_attrs, set_tool_result, span, tool_span
from .llm import LLM, Usage, make_llm
from .prompt import SYSTEM, build_user
from .validate import ValidationInfo, parse_json, validate

log = logging.getLogger("tagger")

_index_cache: dict[tuple[str, str], tuple[Taxonomy, TaxonomyIndex]] = {}
_index_lock = threading.Lock()

REPAIR_NOTE = "\n\nYour previous reply was not valid JSON. Reply again with exactly one JSON object in the required shape."
# An editor rejection only caps a term when the precedent wording is this close to the new provision.
REJECT_SIM = 0.75


@dataclass
class Outcome:
    result: ProvisionResult
    usage: Usage = field(default_factory=Usage)
    meta: dict[str, Any] = field(default_factory=dict)


class Tagger:
    def __init__(self, settings: Settings | None = None, llm: LLM | None = None):
        self.s = settings or Settings()
        self.llm: LLM = llm or make_llm(self.s)

    @property
    def memory(self) -> EditorMemory | None:
        return get_memory(self.s.editor_memory)

    def get_index(self, uri: str | None = None) -> tuple[Taxonomy, TaxonomyIndex]:
        uri = uri or self.s.taxonomy_uri
        key = (uri, self.s.embed_model)
        with _index_lock:
            hit = _index_cache.get(key)
            if hit:
                return hit
        tax = load_taxonomy(uri)
        embedder = self.llm.embed if self.s.embed_model else None
        idx = TaxonomyIndex(tax, embedder=embedder, embed_key=self.s.embed_model, cache_dir=self.s.cache_dir)
        with _index_lock:
            _index_cache[key] = (tax, idx)
        return tax, idx

    def _call(self, model: str, user: str, usage: Usage) -> str:
        with span(f"chat {model}", **{
            "gen_ai.operation.name": "chat", "gen_ai.system": self.s.llm_provider, "gen_ai.request.model": model,
            "gen_ai.request.temperature": self.s.temperature, "gen_ai.request.max_tokens": self.s.max_output_tokens,
        }) as sp:
            res = self.llm.chat_json(model, SYSTEM, user, self.s.max_output_tokens, self.s.temperature)
            usage.add(res.usage)
            set_attrs(sp, **{"gen_ai.response.model": res.model, "gen_ai.usage.input_tokens": res.usage.prompt_tokens,
                             "gen_ai.usage.output_tokens": res.usage.completion_tokens, "cost_usd": res.usage.cost_usd})
            if self.s.trace_content:
                set_attrs(sp, **{"gen_ai.system_instructions": SYSTEM, "gen_ai.prompt": user,
                                 "gen_ai.completion": res.text})
            return res.text

    def _decide(self, model: str, user: str, req: ProvisionRequest, tax: Taxonomy, cands: list[Candidate],
                usage: Usage, rejected: set[str]) -> tuple[ProvisionResult, ValidationInfo]:
        text = self._call(model, user, usage)
        parsed = parse_json(text)
        if parsed is None:
            parsed = parse_json(self._call(model, user + REPAIR_NOTE, usage))
        with tool_span("validate_tags", {"provision_id": req.provision_id, "model": model}) as sp:
            result, info = validate(parsed, req.provision_id, req.text, tax, cands, self.s, rejected)
            set_tool_result(sp, {
                "tags": [t.term_id for t in result.tags], "new_terms": len(result.new_terms),
                "abstained": result.abstain.abstained, "dropped_invalid_id": info.dropped_invalid_id,
                "dropped_not_offered": info.dropped_not_offered, "dropped_evidence": info.dropped_evidence,
                "dropped_low_conf": info.dropped_low_conf, "dropped_new": info.dropped_new})
        return result, info

    def _precedents(self, req: ProvisionRequest, tax: Taxonomy) -> list[Precedent]:
        mem = self.memory
        if mem is None or self.s.precedents <= 0:
            return []
        with tool_span("lookup_editor_precedents", {"text": req.text[:300], "k": self.s.precedents}) as sp:
            precs = mem.lookup(req.text, tax, self.s.precedents, self.s.precedent_min_sim)
            set_tool_result(sp, [{"provision_id": p.record.get("provision_id"), "sim": round(p.sim, 3),
                                  "accepted": p.tag_ids(tax), "rejected": p.rejected_ids(tax)} for p in precs])
        return precs

    def _query(self, req: ProvisionRequest) -> Query:
        return Query(text=req.text, heading=" ".join(req.heading_path),
                     previous=req.previous_provision[-self.s.prev_snippet_chars :],
                     dense_text=" ".join(req.heading_path[-1:]) + " " + req.text)

    def _shortlist(self, req: ProvisionRequest, idx: TaxonomyIndex) -> tuple[Query, list[Candidate]]:
        idx.prf_extra = self.s.feedback_extra
        q = self._query(req)
        return q, idx.shortlist(q, k=self.s.top_k, siblings_per_hit=self.s.siblings_per_hit,
                                max_candidates=self.s.max_candidates)

    @staticmethod
    def _add_precedents(tax: Taxonomy, cands: list[Candidate], precs: list[Precedent]) -> set[str]:
        """Put editor-accepted terms at the top of the shortlist; return terms to cap as editor-rejected."""
        rejected: set[str] = set()
        have = {c.term_id for c in cands}
        top = cands[0].score if cands else 1.0
        for p in precs:
            for tid in p.tag_ids(tax):
                if tid not in have:
                    cands.insert(0, Candidate(tid, top, 0, 1.0, "precedent", via=str(p.record.get("provision_id", ""))))
                    have.add(tid)
            if p.sim >= REJECT_SIM:
                rejected.update(p.rejected_ids(tax))
        return rejected - {tid for p in precs for tid in p.tag_ids(tax)}

    def shortlist_report(self, req: ProvisionRequest, taxonomy_uri: str | None = None) -> dict[str, Any]:
        """The shortlist this provision gets right now, with the reason each candidate is on it. No model call.
        Editor precedents from the provision's own review are left out."""
        tax, idx = self.get_index(taxonomy_uri)
        q, cands = self._shortlist(req, idx)
        doc = req.doc_id or "default"
        precs = [p for p in self._precedents(req, tax)
                 if (p.record.get("doc_id"), p.record.get("provision_id")) != (doc, req.provision_id)]
        rejected = self._add_precedents(tax, cands, precs)
        surf = surface_map(" ".join([req.text, " ".join(req.heading_path), req.previous_provision]))

        def readable(ws: list[str], extra: str = "") -> list[str]:
            m = {**surface_map(extra), **surf}
            return [m.get(w, w) for w in ws]

        rows = []
        for n, c in enumerate(cands, 1):
            t = tax.terms[c.term_id]
            ex = idx.explain(q, c.term_id)
            label_text = " ".join([t.label, " ".join(t.synonyms), t.definition, " ".join(tax.path_labels(c.term_id))])
            for w in ex["words"]:
                w["word"] = readable([w["word"]], label_text)[0]
            rows.append({
                "rank": n, "term_id": c.term_id, "label": t.label, "path": tax.path_labels(c.term_id)[:-1],
                "definition": t.definition, "source": c.source, "found_by": c.found_by, "via": c.via,
                "via_label": tax.terms[c.via].label if c.via in tax.terms else "",
                "score": round(float(c.score), 5), "coverage": round(c.coverage, 2),
                "words": ex["words"], "word_score": ex["word_score"], "parent_bonus": ex["parent_bonus"],
                "feedback_words": readable(ex["feedback_words"], label_text) if c.found_by == "feedback" else [],
                "editor_rejected": c.term_id in rejected,
            })
        counts: dict[str, int] = {}
        for r in rows:
            key = "feedback" if r["found_by"] == "feedback" else r["source"]
            counts[key] = counts.get(key, 0) + 1
        qw = idx._qweights(q)
        return {
            "taxonomy": {"name": tax.name, "terms": len(tax)},
            "settings": {"top_k": self.s.top_k, "max_candidates": self.s.max_candidates,
                         "siblings_per_hit": self.s.siblings_per_hit, "feedback_extra": self.s.feedback_extra,
                         "embeddings": idx.vecs is not None, "editor_memory": self.memory is not None},
            "query_words": sorted(({"word": surf.get(w, w), "weight": round(v, 2)} for w, v in qw.items()),
                                  key=lambda x: -x["weight"]),
            "counts": counts,
            "precedents": [{"provision_id": p.record.get("provision_id"), "similarity": round(p.sim, 2),
                            "accepted": p.tag_ids(tax), "rejected": p.rejected_ids(tax)} for p in precs],
            "candidates": rows,
        }

    def tag(self, req: ProvisionRequest, taxonomy_uri: str | None = None) -> Outcome:
        t0 = time.time()
        usage = Usage()
        meta: dict[str, Any] = {}
        try:
            if len(tokens(req.text)) < 3:
                return Outcome(ProvisionResult.abstained(req.provision_id, "Provision has no substantive content."), usage,
                               {"skipped": "empty"})
            uri = taxonomy_uri or self.s.taxonomy_uri
            with tool_span("load_taxonomy", {"uri": uri}) as sp:
                tax, idx = self.get_index(taxonomy_uri)
                set_tool_result(sp, {"name": tax.name, "terms": len(tax), "digest": tax.digest})
            with tool_span("search_taxonomy", {"text": req.text[:300], "heading_path": req.heading_path,
                                               "top_k": self.s.top_k, "max_candidates": self.s.max_candidates}) as sp:
                q, cands = self._shortlist(req, idx)
                set_tool_result(sp, [c.term_id for c in cands])
            precs = self._precedents(req, tax)
            rejected = self._add_precedents(tax, cands, precs)
            if precs:
                meta["precedents"] = [p.record.get("provision_id") for p in precs]
            meta["shortlist"] = [c.term_id for c in cands]
            user = build_user(req, tax, cands, self.s.prev_snippet_chars, render_precedents(precs, tax))
            result, info = self._decide(self.s.model, user, req, tax, cands, usage, rejected)
            meta.update(model=self.s.model, escalated=False, info=info)
            esc = self.s.escalation_model
            if esc and esc != self.s.model and (result.abstain.abstained or info.max_conf < self.s.escalate_below):
                result2, info2 = self._decide(esc, user, req, tax, cands, usage, rejected)
                result, info = result2, info2
                meta.update(model=esc, escalated=True, info=info2)
            meta["latency_s"] = round(time.time() - t0, 3)
            return Outcome(result, usage, meta)
        except Exception as e:  # never break the strict-JSON contract
            log.exception("tagging failed for %s", req.provision_id)
            meta["error"] = f"{type(e).__name__}: {e}"
            return Outcome(ProvisionResult.abstained(req.provision_id, "Internal error while tagging; routed to editor."),
                           usage, meta)
