"""Editor memory: decisions saved by the editor console, reused as precedents on similar provisions.

One JSONL record per reviewed provision (the latest record for a provision wins):

  {"ts": 1733480000.0, "editor": "dk", "taxonomy": "<digest>", "doc_id": "d1", "provision_id": "p1",
   "text": "...", "heading_path": ["..."],
   "final_tags": [{"term_id": "OBL.DISC.TIMING", "evidence": "..."}], "rejected_tags": ["OBL.DISC"],
   "approved_new_terms": [{"label": "...", "parent_id": "...", "rationale": "...", "evidence": "..."}],
   "rejected_new_terms": ["..."], "abstain_confirmed": false, "note": ""}

Precedents feed three things: extra shortlist candidates, a short block in the prompt, and a confidence cap on a
term an editor rejected for near-identical wording. Approved new-term labels are reused across documents.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .taxonomy.models import Taxonomy
from .taxonomy.text import tokens

_instances: dict[str, "EditorMemory"] = {}
_instances_lock = threading.Lock()


@dataclass
class Precedent:
    sim: float
    record: dict[str, Any]

    def tag_ids(self, tax: Taxonomy) -> list[str]:
        return [t["term_id"] for t in self.record.get("final_tags", []) if t.get("term_id") in tax.terms]

    def rejected_ids(self, tax: Taxonomy) -> list[str]:
        return [t for t in self.record.get("rejected_tags", []) if t in tax.terms]


def _jacc(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _cos(a: set[str], b: set[str]) -> float:
    """Set cosine: less penalised than Jaccard when one provision has an extra clause."""
    return len(a & b) / (len(a) * len(b)) ** 0.5 if a and b else 0.0


class EditorMemory:
    def __init__(self, path: str):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._mtime = -1.0
        self._records: dict[tuple[str, str], dict[str, Any]] = {}
        self._toks: dict[tuple[str, str], set[str]] = {}
        self._reload()

    @staticmethod
    def _key(rec: dict[str, Any]) -> tuple[str, str]:
        return str(rec.get("doc_id") or ""), str(rec.get("provision_id") or "")

    def _index(self, rec: dict[str, Any]) -> None:
        k = self._key(rec)
        self._records[k] = rec
        self._toks[k] = set(tokens(rec.get("text", "")))

    def _reload(self) -> None:
        try:
            mtime = os.path.getmtime(self.path)
        except OSError:
            return
        if mtime == self._mtime:
            return
        recs: dict[tuple[str, str], dict[str, Any]] = {}
        for line in self.path.read_text().splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                    recs[self._key(r)] = r
                except ValueError:
                    continue
        with self._lock:
            self._records, self._toks = {}, {}
            for r in recs.values():
                self._index(r)
            self._mtime = mtime

    def __len__(self) -> int:
        return len(self._records)

    def records(self) -> list[dict[str, Any]]:
        self._reload()
        with self._lock:
            return list(self._records.values())

    def get(self, doc_id: str, provision_id: str) -> dict[str, Any] | None:
        self._reload()
        with self._lock:
            return self._records.get((doc_id or "", provision_id or ""))

    def record(self, rec: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self.path.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._index(rec)
            try:
                self._mtime = os.path.getmtime(self.path)
            except OSError:
                pass

    def lookup(self, text: str, tax: Taxonomy, k: int = 2, min_sim: float = 0.35) -> list[Precedent]:
        self._reload()
        q = set(tokens(text))
        with self._lock:
            scored = []
            for key, rec in self._records.items():
                sim = _cos(q, self._toks[key])
                if sim < min_sim:
                    continue
                if not (rec.get("final_tags") or rec.get("rejected_tags") or rec.get("approved_new_terms")
                        or rec.get("abstain_confirmed")):
                    continue
                if any(t.get("term_id") not in tax.terms for t in rec.get("final_tags", [])):
                    continue  # reviewed against a different taxonomy
                scored.append(Precedent(sim, rec))
        scored.sort(key=lambda p: -p.sim)
        return scored[:k]

    def approved_label(self, parent_id: str, label: str, min_sim: float = 0.6) -> str | None:
        lt = set(tokens(label))
        best, best_s = None, 0.0
        for rec in self.records():
            for n in rec.get("approved_new_terms", []):
                if n.get("parent_id") != parent_id:
                    continue
                s = _jacc(lt, set(tokens(n.get("label", ""))))
                if s >= min_sim and s > best_s:
                    best, best_s = n["label"], s
        return best


def get_memory(path: str) -> EditorMemory | None:
    if not path:
        return None
    with _instances_lock:
        m = _instances.get(path)
        if m is None:
            m = _instances[path] = EditorMemory(path)
        return m


def render_precedents(precs: list[Precedent], tax: Taxonomy, snippet_chars: int = 220) -> str:
    lines = []
    for i, p in enumerate(precs, 1):
        r = p.record
        text = " ".join(r.get("text", "").split())
        if len(text) > snippet_chars:
            text = text[: snippet_chars - 3].rsplit(" ", 1)[0] + "..."
        parts = []
        acc = [f"{tid} ({tax.terms[tid].label})" for tid in p.tag_ids(tax)]
        rej = [f"{tid} ({tax.terms[tid].label})" for tid in p.rejected_ids(tax)]
        news = [f"\"{n['label']}\" under {n['parent_id']}" for n in r.get("approved_new_terms", [])
                if n.get("parent_id") in tax.terms]
        if acc:
            parts.append("accepted: " + ", ".join(acc))
        if rej:
            parts.append("rejected: " + ", ".join(rej))
        if news:
            parts.append("approved new term: " + ", ".join(news))
        if r.get("abstain_confirmed") and not acc and not news:
            parts.append("editor confirmed: no tag applies")
        lines.append(f"{i}. \"{text}\" -> " + "; ".join(parts))
    return "\n".join(lines)
