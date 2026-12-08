"""Hybrid retrieval over a taxonomy: BM25 + optional dense embeddings, fused with RRF, expanded via hierarchy."""
from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .models import Taxonomy
from .text import tokens

Embedder = Callable[[Sequence[str]], "np.ndarray"]


@dataclass
class Candidate:
    term_id: str
    score: float
    rank: int
    coverage: float
    source: str  # hit | parent | sibling | child | precedent
    via: str = ""  # for parent / sibling / child: the hit that brought this term in
    found_by: str = ""  # for hits: keywords | meaning | keywords+meaning | feedback


@dataclass
class Query:
    text: str
    heading: str = ""
    previous: str = ""
    dense_text: str = ""


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.6):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.dl = np.array([len(d) for d in docs], dtype=float)
        self.avg = max(self.dl.mean(), 1.0)
        self.post: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for w, c in Counter(d).items():
                self.post[w].append((i, c))
        self.idf = {w: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.post.items()}

    def scores(self, qweights: dict[str, float]) -> np.ndarray:
        s = np.zeros(self.n)
        for w, qw in qweights.items():
            p = self.post.get(w)
            if not p:
                continue
            idf = self.idf[w]
            for i, tf in p:
                denom = tf + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avg)
                s[i] += qw * idf * tf * (self.k1 + 1) / denom
        return s


class TaxonomyIndex:
    def __init__(self, taxonomy: Taxonomy, embedder: Embedder | None = None, embed_key: str = "",
                 cache_dir: str | None = None):
        self.tax = taxonomy
        self.ids = list(taxonomy.terms)
        self.pos = {t: i for i, t in enumerate(self.ids)}
        self._label_tokens: list[set[str]] = []
        self._fields: list[dict[str, set[str]]] = []
        docs = []
        for tid in self.ids:
            t = taxonomy.terms[tid]
            path = taxonomy.path_labels(tid)[:-1]
            docs.append(tokens(t.label) * 3 + tokens(" ".join(t.synonyms)) * 2 + tokens(t.definition) + tokens(" ".join(path)))
            self._label_tokens.append(set(tokens(t.label)) | {w for s in t.synonyms for w in tokens(s)})
            self._fields.append({"label": set(tokens(t.label)), "synonyms": set(tokens(" ".join(t.synonyms))),
                                 "definition": set(tokens(t.definition)), "parent path": set(tokens(" ".join(path)))})
        self._docs = [Counter(d) for d in docs]
        self.bm25 = BM25(docs)
        self.parent_pos = np.array([self.pos.get(taxonomy.parent(t) or "", -1) for t in self.ids])
        self.parent_boost = 0.5
        self.prf_docs = 8
        self.prf_weight = 0.4
        self.prf_extra = 8
        self.embedder = embedder
        self.vecs: np.ndarray | None = None
        if embedder is not None:
            self.vecs = self._term_vectors(embed_key, cache_dir)

    def _term_vectors(self, embed_key: str, cache_dir: str | None) -> np.ndarray:
        assert self.embedder is not None
        path = None
        if cache_dir:
            h = hashlib.sha256(f"{self.tax.digest}|{embed_key}".encode()).hexdigest()[:16]
            path = Path(cache_dir) / f"emb_{h}.npy"
            if path.exists():
                return np.load(path)
        texts = []
        for tid in self.ids:
            t = self.tax.terms[tid]
            texts.append(f"{' > '.join(self.tax.path_labels(tid))}. {t.definition} {' '.join(t.synonyms)}".strip())
        v = np.asarray(self.embedder(texts), dtype=np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, v)
        return v

    def _qweights(self, q: Query) -> dict[str, float]:
        w: dict[str, float] = defaultdict(float)
        for part, weight in ((q.text, 1.0), (q.heading, 0.6), (q.previous, 0.15)):
            for t, c in Counter(tokens(part)).items():
                w[t] += weight * (1 + math.log(c))
        return w

    def coverage(self, term_id: str, qtokens: set[str]) -> float:
        lt = self._label_tokens[self.pos[term_id]]
        return len(lt & qtokens) / len(lt) if lt else 0.0

    def _bm25(self, qw: dict[str, float]) -> np.ndarray:
        bm = self.bm25.scores(qw)
        has_par = self.parent_pos >= 0
        return bm + self.parent_boost * np.where(has_par, bm[np.where(has_par, self.parent_pos, 0)], 0.0)

    def _feedback(self, qw: dict[str, float], bm: np.ndarray) -> dict[str, float]:
        """Pseudo-relevance feedback: add the vocabulary of the top hits (labels, synonyms, parent labels) to the
        query, so a term whose own words do not appear in the provision ("deadline" for "not later than the third
        business day") can still be found through its neighbours."""
        top = [int(i) for i in np.argsort(-bm)[: self.prf_docs] if bm[i] > 0]
        if not top:
            return qw
        counts: Counter[str] = Counter()
        for i in top:
            tid = self.ids[i]
            words = set(self._label_tokens[i])
            par = self.tax.parent(tid)
            if par:
                words |= self._label_tokens[self.pos[par]]
            counts.update(words)
        out = dict(qw)
        for w, c in counts.items():
            if w not in qw and c >= 2:
                out[w] = self.prf_weight * c / len(top)
        return out

    def search(self, q: Query, k: int) -> list[tuple[str, float]]:
        return [(tid, s) for tid, s, _ in self._search(q, k)]

    def _search(self, q: Query, k: int) -> list[tuple[str, float, str]]:
        """(term_id, fused score, found_by) for the top k hits plus feedback extras."""
        qw = self._qweights(q)
        bm = self._bm25(qw)
        order_bm = np.argsort(-bm)[: max(k * 2, 60)]
        ranks: dict[int, float] = {}
        by_kw: set[int] = set()
        by_dense: set[int] = set()
        for r, i in enumerate(order_bm):
            if bm[i] > 0:
                ranks[int(i)] = ranks.get(int(i), 0.0) + 1.0 / (60 + r)
                by_kw.add(int(i))
        if self.vecs is not None and self.embedder is not None:
            qv = np.asarray(self.embedder([q.dense_text or q.text]), dtype=np.float32)[0]
            qv /= np.linalg.norm(qv) + 1e-9
            sims = self.vecs @ qv
            for r, i in enumerate(np.argsort(-sims)[: max(k * 2, 60)]):
                ranks[int(i)] = ranks.get(int(i), 0.0) + 1.0 / (60 + r)
                by_dense.add(int(i))
        top = sorted(ranks.items(), key=lambda kv: -kv[1])[:k]
        how = {(True, False): "keywords", (False, True): "meaning", (True, True): "keywords+meaning"}
        out = [(self.ids[i], s, how.get((i in by_kw, i in by_dense), "keywords")) for i, s in top]
        if self.prf_extra:
            # Feedback only adds terms; it never pushes out a direct hit.
            fb = self._bm25(self._feedback(qw, bm))
            have = {i for i, _ in top}
            floor = top[-1][1] if top else 0.0
            extra = [int(i) for i in np.argsort(-fb) if fb[i] > 0 and int(i) not in have][: self.prf_extra]
            out += [(self.ids[i], floor * 0.99, "feedback") for i in extra]
        return out

    def explain(self, q: Query, term_id: str) -> dict:
        """Why a term scores what it does: each matching query word with its keyword-score share, the term fields it
        appears in and the query part it came from, the bonus inherited from the parent's score, and the words a
        feedback search would add."""
        qw = self._qweights(q)
        parts = {"provision": set(tokens(q.text)), "heading": set(tokens(q.heading)), "previous": set(tokens(q.previous))}
        i = self.pos[term_id]
        words = []
        for w, weight in qw.items():
            tf = self._docs[i].get(w, 0)
            if not tf:
                continue
            words.append({"word": w, "score": round(float(self._contrib(i, w, weight, tf)), 3),
                          "fields": [f for f, ws in self._fields[i].items() if w in ws],
                          "from": [p for p, ws in parts.items() if w in ws]})
        words.sort(key=lambda x: -x["score"])
        par = int(self.parent_pos[i])
        parent_bonus = 0.0
        if par >= 0:
            parent_bonus = self.parent_boost * sum(self._contrib(par, w, wt, self._docs[par].get(w, 0))
                                                   for w, wt in qw.items() if self._docs[par].get(w))
        fb_words = []
        if self.prf_extra:
            fq = self._feedback(qw, self._bm25(qw))
            fb_words = sorted(w for w in fq if w not in qw and self._docs[i].get(w))
        return {"words": words, "word_score": round(float(sum(x["score"] for x in words)), 3),
                "parent_bonus": round(float(parent_bonus), 3), "feedback_words": fb_words}

    def _contrib(self, i: int, w: str, weight: float, tf: int) -> float:
        b = self.bm25
        idf = b.idf.get(w, 0.0)
        return weight * idf * tf * (b.k1 + 1) / (tf + b.k1 * (1 - b.b + b.b * b.dl[i] / b.avg))

    def shortlist(self, q: Query, k: int = 30, siblings_per_hit: int = 2, max_candidates: int = 45,
                  children_per_hit: int = 4) -> list[Candidate]:
        qtok = set(tokens(q.text)) | set(tokens(q.heading))
        found = self._search(q, k)
        hits = [(tid, s) for tid, s, _ in found]
        out: dict[str, Candidate] = {}
        for rank, (tid, s, how) in enumerate(found):
            out[tid] = Candidate(tid, s, rank, self.coverage(tid, qtok), "hit", found_by=how)
        extra: list[Candidate] = []
        for rank, (tid, s) in enumerate(hits):
            par = self.tax.parent(tid)
            if par and par not in out and all(c.term_id != par for c in extra):
                extra.append(Candidate(par, s * 0.9, rank, self.coverage(par, qtok), "parent", via=tid))
        for rank, (tid, s) in enumerate(hits[:8]):
            n = 0
            for sib in self.tax.siblings(tid):
                if n >= siblings_per_hit:
                    break
                if sib not in out and all(c.term_id != sib for c in extra):
                    extra.append(Candidate(sib, s * 0.5, rank, self.coverage(sib, qtok), "sibling", via=tid))
                    n += 1
            if not self.tax.is_leaf(tid):
                kids = sorted(self.tax.children[tid], key=lambda c: -self.coverage(c, qtok))[:children_per_hit]
                for c in kids:
                    if c not in out and all(x.term_id != c for x in extra):
                        extra.append(Candidate(c, s * 0.6, rank, self.coverage(c, qtok), "child", via=tid))
        room = max_candidates - len(out)
        parents = [c for c in extra if c.source == "parent"]
        rest = [c for c in extra if c.source != "parent"]
        for c in (parents + rest)[: max(room, 0)]:
            out[c.term_id] = c
        return sorted(out.values(), key=lambda c: (-c.score, c.rank))
