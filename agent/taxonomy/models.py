from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Term:
    id: str
    label: str
    definition: str = ""
    synonyms: tuple[str, ...] = ()
    parent_id: str | None = None

    def search_text(self, path_labels: list[str]) -> str:
        parts = [self.label, self.label, " ".join(self.synonyms), self.definition, " ".join(path_labels)]
        return " ".join(p for p in parts if p)


@dataclass
class Taxonomy:
    terms: dict[str, Term]
    name: str = "taxonomy"
    children: dict[str, list[str]] = field(default_factory=dict)
    roots: list[str] = field(default_factory=list)
    _digest: str = ""
    # What the loader found (source, column mapping, hierarchy source, problems); see agent/taxonomy/check.py.
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.children = {tid: [] for tid in self.terms}
        self.roots = []
        for t in self.terms.values():
            if t.parent_id and t.parent_id in self.terms:
                self.children[t.parent_id].append(t.id)
            else:
                self.roots.append(t.id)
        h = hashlib.sha256()
        for tid in sorted(self.terms):
            t = self.terms[tid]
            h.update(json.dumps([t.id, t.label, t.definition, list(t.synonyms), t.parent_id]).encode())
        self._digest = h.hexdigest()[:16]

    @property
    def digest(self) -> str:
        return self._digest

    def __len__(self) -> int:
        return len(self.terms)

    def __contains__(self, term_id: object) -> bool:
        return term_id in self.terms

    def parent(self, term_id: str) -> str | None:
        t = self.terms.get(term_id)
        if t and t.parent_id in self.terms:
            return t.parent_id
        return None

    def ancestors(self, term_id: str) -> list[str]:
        out: list[str] = []
        seen = {term_id}
        cur = self.parent(term_id)
        while cur and cur not in seen:
            out.append(cur)
            seen.add(cur)
            cur = self.parent(cur)
        return out

    def path_ids(self, term_id: str) -> list[str]:
        return list(reversed(self.ancestors(term_id))) + [term_id]

    def path_labels(self, term_id: str) -> list[str]:
        return [self.terms[i].label for i in self.path_ids(term_id)]

    def siblings(self, term_id: str) -> list[str]:
        p = self.parent(term_id)
        pool = self.children.get(p, []) if p else self.roots
        return [s for s in pool if s != term_id]

    def is_leaf(self, term_id: str) -> bool:
        return not self.children.get(term_id)

    def depth(self, term_id: str) -> int:
        return len(self.ancestors(term_id)) + 1

    def relation(self, a: str, b: str) -> str:
        """exact | parent_child | other, where parent_child means direct parent or child."""
        if a == b:
            return "exact"
        if self.parent(a) == b or self.parent(b) == a:
            return "parent_child"
        return "other"
