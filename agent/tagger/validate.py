"""Deterministic post-processing: the model proposes, code disposes."""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from ..config import Settings
from ..schema import Abstain, NewTerm, ProvisionResult, Tag
from ..taxonomy.index import Candidate
from ..taxonomy.models import Taxonomy
from ..taxonomy.text import tokens
from . import calibration

_QUOTES = {"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'", "\u2013": "-", "\u2014": "-", "\u00a0": " "}


def _norm_map(s: str) -> tuple[str, list[int]]:
    out: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(s):
        if ch.isspace():
            if out and out[-1] != " ":
                out.append(" ")
                idx.append(i)
            continue
        ch = _QUOTES.get(ch, ch)
        for cc in unicodedata.normalize("NFKC", ch).lower():
            out.append(cc)
            idx.append(i)
    while out and out[-1] == " ":
        out.pop()
        idx.pop()
    return "".join(out), idx


def _locate(ntext: str, imap: list[int], text: str, needle: str) -> str | None:
    nn, _ = _norm_map(needle)
    nn = nn.strip()
    if len(nn) < 3:
        return None
    for cand in (nn, nn.strip(" .,;:"), nn.strip(" .,;:\"'()")):
        if len(cand) < 3:
            continue
        i = ntext.find(cand)
        if i >= 0:
            return text[imap[i] : imap[i + len(cand) - 1] + 1]
    return None


def _whole_words(text: str, span: str) -> str:
    """Widen a substring of `text` so it neither starts nor ends inside a word."""
    span = span.strip()
    i = text.find(span)
    if i < 0 or not span:
        return span
    j = i + len(span)
    while i > 0 and text[i - 1].isalnum() and text[i].isalnum():
        i -= 1
    while j < len(text) and text[j].isalnum() and text[j - 1].isalnum():
        j += 1
    return text[i:j]


def find_span(text: str, evidence: str) -> str | None:
    """Return the exact substring of `text` (whole words) that the evidence refers to, or None."""
    got = _find_span(text, evidence)
    return _whole_words(text, got) if got else None


def _find_span(text: str, evidence: str) -> str | None:
    if not evidence or not evidence.strip():
        return None
    if evidence in text:
        return evidence
    ntext, imap = _norm_map(text)
    got = _locate(ntext, imap, text, evidence)
    if got:
        return got
    pieces = [p.strip() for p in re.split(r"\.\.\.|\u2026", evidence) if len(p.strip()) >= 12]
    found = [g for g in (_locate(ntext, imap, text, p) for p in pieces) if g]
    if found:
        return max(found, key=len)
    nev, _ = _norm_map(evidence)
    if len(nev) < 12:
        return None
    m = SequenceMatcher(None, ntext, nev, autojunk=False).find_longest_match(0, len(ntext), 0, len(nev))
    if m.size >= max(12, int(0.8 * len(nev))):
        return text[imap[m.a] : imap[m.a + m.size - 1] + 1]
    return None


def parse_json(raw: str) -> dict[str, Any] | None:
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    for cand in (raw, raw[raw.find("{") : raw.rfind("}") + 1] if "{" in raw else ""):
        if not cand:
            continue
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


@dataclass
class ValidationInfo:
    parsed: bool = True
    max_conf: float = 0.0
    model_abstained: bool = False
    dropped_invalid_id: int = 0
    dropped_not_offered: int = 0
    dropped_evidence: int = 0
    dropped_low_conf: int = 0
    dropped_new: int = 0
    reasons: list[str] = field(default_factory=list)


def _resolve_id(tax: Taxonomy, raw: Any, upper: dict[str, str]) -> str | None:
    if not isinstance(raw, str):
        return None
    r = raw.strip()
    if r in tax.terms:
        return r
    return upper.get(re.sub(r"\s+", "", r).upper())


def _to_conf(v: Any) -> float:
    try:
        f = float(str(v).strip().rstrip("%"))
        if f > 1.0:
            f = f / 100.0 if f <= 100 else 1.0
        return min(max(f, 0.0), 1.0)
    except Exception:
        return 0.5


def _jacc(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


REJECTED_CAP = 0.4


def _with_hints(reason: str, ids: list[str], tax: Taxonomy, limit: int = 300) -> str:
    if not ids:
        return reason[:limit]
    hint = " Closest candidates: " + "; ".join(f"{i} ({tax.terms[i].label})" for i in ids[:3]) + "."
    base = reason.rstrip()
    if len(base) + len(hint) > limit:
        base = base[: max(limit - len(hint) - 3, 40)].rstrip() + "..."
    return (base + hint)[:limit]


def validate(parsed: dict[str, Any] | None, provision_id: str, text: str, tax: Taxonomy,
             cands: list[Candidate], s: Settings,
             rejected: set[str] | None = None) -> tuple[ProvisionResult, ValidationInfo]:
    """`rejected`: term IDs an editor rejected on a near-identical provision; their confidence is capped."""
    info = ValidationInfo()
    hits = [c.term_id for c in cands if c.source in ("hit", "precedent")]
    if parsed is None:
        info.parsed = False
        return ProvisionResult.abstained(
            provision_id, _with_hints("Model output could not be parsed; routed to editor.", hits, tax)), info
    cal = calibration.load(s.calibration_file)
    rejected = rejected or set()
    proposed: list[tuple[float, str]] = []
    raw_conf: dict[str, float] = {}
    upper = {re.sub(r"\s+", "", t).upper(): t for t in tax.terms}
    offered = {c.term_id: c for c in cands}

    raw_abs = parsed.get("abstain")
    if isinstance(raw_abs, dict):
        info.model_abstained = bool(raw_abs.get("abstained"))
        model_reason = str(raw_abs.get("reason") or "")
    else:
        info.model_abstained = bool(raw_abs)
        model_reason = str(raw_abs) if isinstance(raw_abs, str) else ""

    tags: dict[str, Tag] = {}
    for t in parsed.get("tags") or []:
        if not isinstance(t, dict):
            continue
        tid = _resolve_id(tax, t.get("term_id"), upper)
        if tid is None:
            info.dropped_invalid_id += 1
            continue
        if tid not in offered:
            info.dropped_not_offered += 1
            continue
        ev = find_span(text, str(t.get("evidence") or ""))
        if ev is None:
            info.dropped_evidence += 1
            continue
        conf = _to_conf(t.get("confidence", 0.5))
        if s.conf_gamma != 1.0:
            conf = conf ** s.conf_gamma
        c = offered[tid]
        if c.coverage == 0 and c.rank > 10:
            conf = min(conf, s.low_retrieval_cap)
        if tid in rejected:
            conf = min(conf, REJECTED_CAP)
        proposed.append((conf, tid))
        # Keep / abstain thresholds are tuned on the model's own scale; calibration only changes what is reported.
        if conf < s.min_tag_confidence:
            info.dropped_low_conf += 1
            continue
        if tid not in raw_conf or conf > raw_conf[tid]:
            raw_conf[tid] = conf
            tags[tid] = Tag(term_id=tid, confidence=round(cal(conf) if cal else conf, 3), evidence=ev)

    for tid in list(tags):
        for other in list(tags):
            if other != tid and tid in tax.ancestors(other):
                a, b = tags[tid].evidence, tags[other].evidence
                if a in b or b in a:
                    tags.pop(tid, None)
                    break
    ordered = sorted(tags.values(), key=lambda t: -raw_conf[t.term_id])[: s.max_tags]

    label_sets = [set(tokens(t.label)) for t in tax.terms.values()]
    news: list[NewTerm] = []
    for n in parsed.get("new_terms") or []:
        if not isinstance(n, dict):
            continue
        parent = _resolve_id(tax, n.get("parent_id"), upper)
        label = re.sub(r"\s+", " ", str(n.get("label") or "")).strip()[:80]
        ev = find_span(text, str(n.get("evidence") or ""))
        if parent is None or not label or ev is None:
            info.dropped_new += 1
            continue
        ls = set(tokens(label))
        if any(_jacc(ls, o) >= 0.85 for o in label_sets) or any(_jacc(ls, set(tokens(x.label))) >= 0.85 for x in news):
            info.dropped_new += 1
            continue
        if any(raw_conf[t.term_id] >= 0.6 and (t.evidence in ev or ev in t.evidence) for t in ordered):
            info.dropped_new += 1
            continue
        rationale = re.sub(r"\s+", " ", str(n.get("rationale") or "")).strip() or "No existing term describes this requirement."
        news.append(NewTerm(label=label, parent_id=parent, rationale=rationale[:400], evidence=ev))
    news = news[:2]

    info.max_conf = max((raw_conf[t.term_id] for t in ordered), default=0.0)

    reason = ""
    if not ordered and not news:
        reason = model_reason or "No taxonomy term is supported by verbatim evidence in the provision."
    elif info.model_abstained and not news and info.max_conf < 0.75:
        reason = model_reason or "Model was not confident about any tag."
    elif ordered and not news and info.max_conf < s.abstain_below:
        reason = "Best candidate tag has low confidence; needs editor review."
    if reason:
        keep = s.keep_tags_on_abstain
        seen = [tid for _, tid in sorted(proposed, key=lambda x: -x[0])]
        hints = list(dict.fromkeys(seen + ([] if seen else hits)))
        return ProvisionResult(
            provision_id=provision_id, tags=ordered if keep else [], new_terms=news if keep else [],
            abstain=Abstain(abstained=True, reason=_with_hints(reason, [] if keep else hints, tax)),
        ), info
    return ProvisionResult(provision_id=provision_id, tags=ordered, new_terms=news,
                           abstain=Abstain(abstained=False, reason="")), info
