#!/usr/bin/env python3
"""Editor console: review the tagger's first pass, accept / reject / fix tags, approve new terms, see taxonomy gaps.

Every saved review is appended to the decisions file (EDITOR_MEMORY). The tagger reads that file as precedents, so
editor work makes the next pass more consistent. Standard library only; local use.

  python -m editor.server --run runs/<timestamp> --split dev          # review an eval run
  python -m editor.server --provisions my_doc.jsonl --llm litellm      # tag a document, then review it
  python -m editor.server                                              # empty queue; use "Try a provision"
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from agent.config import Settings
from agent.gaps import cluster_gaps
from agent.memory import EditorMemory, get_memory
from agent.schema import ProvisionRequest, ProvisionResult
from agent.service import Service
from agent.tagger.offline import HeuristicLLM
from agent.tagger.validate import find_span
from agent.taxonomy.index import Query

STATIC = Path(__file__).parent / "static"
def bucket(result: dict[str, Any], threshold: float = 0.6) -> str:
    if result["abstain"]["abstained"]:
        return "abstain"
    if result["new_terms"]:
        return "new_term"
    if any(t["confidence"] < threshold for t in result["tags"]):
        return "low_conf"
    return "auto_accept" if result["tags"] else "no_tags"


class EditorState:
    def __init__(self, settings: Settings, service: Service, decisions: str, live_label: str):
        self.s = settings
        self.service = service
        self.memory: EditorMemory = get_memory(decisions)  # same instance the tagger reads precedents from
        self.live_label = live_label
        self.tax, self.idx = service.tagger.get_index(settings.taxonomy_uri)
        self.items: dict[str, dict[str, Any]] = {}
        self.order: list[str] = []
        self._lock = threading.Lock()

    def _key(self, doc_id: str, pid: str) -> str:
        return f"{doc_id}::{pid}"

    def add(self, req: dict[str, Any], result: dict[str, Any], usage: dict[str, Any] | None = None,
            meta: dict[str, Any] | None = None) -> dict[str, Any]:
        r = ProvisionRequest(**req)
        doc = r.doc_id or "default"
        item = {
            "key": self._key(doc, r.provision_id), "provision_id": r.provision_id, "doc_id": doc, "text": r.text,
            "heading_path": r.heading_path, "previous_provision": r.previous_provision, "result": result,
            "usage": usage, "bucket": bucket(result, self.s.auto_accept_threshold), "precedents": (meta or {}).get("precedents", []),
        }
        with self._lock:
            if item["key"] not in self.items:
                self.order.append(item["key"])
            self.items[item["key"]] = item
        return item

    def tag(self, req: dict[str, Any]) -> dict[str, Any]:
        r = ProvisionRequest(**req)
        outcome = self.service.tagger.tag(r)
        self.service._canonical_new_terms(self.service._session(r.doc_id or "default"), outcome.result)
        return self.add(req, outcome.result.model_dump(), outcome.usage.to_dict(), outcome.meta)

    def term(self, tid: str) -> dict[str, Any] | None:
        t = self.tax.terms.get(tid)
        if not t:
            return None
        return {"id": t.id, "label": t.label, "definition": t.definition, "synonyms": list(t.synonyms),
                "parent_id": self.tax.parent(tid), "path": self.tax.path_labels(tid),
                "children": self.tax.children.get(tid, [])[:30]}

    def terms_for(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        ids: set[str] = set()
        for it in items:
            ids.update(t["term_id"] for t in it["result"]["tags"])
            ids.update(n["parent_id"] for n in it["result"]["new_terms"])
            d = it.get("decision") or {}
            ids.update(t["term_id"] for t in d.get("final_tags", []))
        return {i: self.term(i) for i in ids if i in self.tax.terms}

    def search(self, q: str, k: int = 12) -> list[dict[str, Any]]:
        q = q.strip()
        if not q:
            return []
        exact = [tid for tid in self.tax.terms if tid.lower().startswith(q.lower())][:k]
        hits = [tid for tid, _ in self.idx.search(Query(text=q), k)]
        return [self.term(t) for t in dict.fromkeys(exact + hits)][:k]

    def candidates(self, key: str, k: int = 8) -> list[dict[str, Any]]:
        it = self.items[key]
        q = Query(text=it["text"], heading=" ".join(it["heading_path"]), previous=it["previous_provision"][-300:])
        cands = self.idx.shortlist(q, k=self.s.top_k, siblings_per_hit=self.s.siblings_per_hit,
                                   max_candidates=self.s.max_candidates)
        return [self.term(c.term_id) for c in cands if c.source == "hit"][:k]

    def shortlist(self, key: str) -> dict[str, Any]:
        it = self.items[key]
        req = ProvisionRequest(provision_id=it["provision_id"], doc_id=it["doc_id"], text=it["text"],
                               heading_path=it["heading_path"], previous_provision=it["previous_provision"])
        rep = self.service.tagger.shortlist_report(req, self.s.taxonomy_uri)
        chosen = {t["term_id"] for t in it["result"]["tags"]}
        d = self.memory.get(it["doc_id"], it["provision_id"]) or {}
        final = {t["term_id"] for t in d.get("final_tags", [])}
        listed = set()
        for c in rep["candidates"]:
            c["chosen"], c["editor_kept"] = c["term_id"] in chosen, c["term_id"] in final
            listed.add(c["term_id"])
        rep["missing"] = [{"term_id": t, "label": self.tax.terms[t].label, "why": "chosen by the AI" if t in chosen else "added by the editor"}
                          for t in sorted((chosen | final) - listed) if t in self.tax.terms]
        rep["reviewed"] = bool(d)
        return rep

    def with_decision(self, it: dict[str, Any]) -> dict[str, Any]:
        return {**it, "decision": self.memory.get(it["doc_id"], it["provision_id"])}

    def state(self) -> dict[str, Any]:
        with self._lock:
            items = [self.with_decision(self.items[k]) for k in self.order]
        return {"taxonomy": {"name": self.tax.name, "terms": len(self.tax), "digest": self.tax.digest},
                "live": self.live_label, "decisions_file": str(self.memory.path), "items": items,
                "terms": self.terms_for(items), "stats": self.stats(items)}

    def stats(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        acts: dict[str, int] = {"accepted": 0, "rejected": 0, "replaced": 0, "added": 0}
        reviewed = 0
        for it in items:
            d = it.get("decision")
            if not d:
                continue
            reviewed += 1
            for a in d.get("actions", []):
                acts[a["action"]] = acts.get(a["action"], 0) + 1
        model_judged = acts["accepted"] + acts["rejected"] + acts["replaced"]
        tok = sum((it.get("usage") or {}).get("total_tokens", 0) for it in items)
        cost = sum((it.get("usage") or {}).get("cost_usd", 0.0) for it in items)
        buckets: dict[str, int] = {}
        for it in items:
            buckets[it["bucket"]] = buckets.get(it["bucket"], 0) + 1
        secs = [d["seconds"] for it in items if (d := it.get("decision")) and d.get("editor") != "bulk"
                and isinstance(d.get("seconds"), (int, float)) and d["seconds"] > 0]
        avg = sum(secs) / len(secs) if secs else None
        bulk = buckets.get("auto_accept", 0)
        return {"total": len(items), "reviewed": reviewed, "actions": acts, "buckets": buckets,
                "acceptance_rate": acts["accepted"] / model_judged if model_judged else None,
                "tokens": tok, "cost_usd": round(cost, 6), "memory_size": len(self.memory),
                "auto_accept_threshold": self.s.auto_accept_threshold, "bulk_acceptable": bulk,
                "bulk_share": bulk / len(items) if items else 0.0,
                "avg_review_seconds": round(avg, 1) if avg is not None else None,
                "minutes_saved": round(bulk * avg / 60, 1) if avg is not None else None}

    def save(self, body: dict[str, Any]) -> dict[str, Any]:
        it = self.items.get(body.get("key", ""))
        if it is None:
            raise ValueError("unknown provision")
        final, problems = [], []
        for t in body.get("final_tags", []):
            tid = t.get("term_id")
            ev = find_span(it["text"], t.get("evidence", "")) if t.get("evidence") else None
            if tid not in self.tax.terms:
                problems.append(f"unknown term ID {tid}")
            elif ev is None:
                problems.append(f"evidence for {tid} is not a span of the provision")
            else:
                final.append({"term_id": tid, "evidence": ev})
        news = []
        for n in body.get("approved_new_terms", []):
            ev = find_span(it["text"], n.get("evidence", ""))
            label = " ".join(str(n.get("label", "")).split())[:80]
            if n.get("parent_id") not in self.tax.terms or not label or ev is None:
                problems.append(f"new term '{label or '?'}' needs a label, a real parent and verbatim evidence")
            else:
                news.append({"label": label, "parent_id": n["parent_id"], "rationale": str(n.get("rationale", ""))[:400],
                             "evidence": ev})
        if problems:
            raise ValueError("; ".join(problems))
        rec = {
            "ts": time.time(), "editor": str(body.get("editor") or "editor")[:40], "taxonomy": self.tax.digest,
            "doc_id": it["doc_id"], "provision_id": it["provision_id"], "text": it["text"],
            "heading_path": it["heading_path"], "final_tags": final,
            "rejected_tags": [t for t in body.get("rejected_tags", []) if t in self.tax.terms],
            "approved_new_terms": news, "rejected_new_terms": [str(x)[:80] for x in body.get("rejected_new_terms", [])],
            "abstain_confirmed": not final and not news, "note": str(body.get("note", ""))[:500],
            "model_tags": [{"term_id": t["term_id"], "confidence": t["confidence"]} for t in it["result"]["tags"]],
            "actions": [a for a in body.get("actions", []) if a.get("action") in ("accepted", "rejected", "replaced", "added")],
            "seconds": body.get("seconds"),
        }
        self.memory.record(rec)
        return self.with_decision(it)

    def bulk_accept(self) -> int:
        n = 0
        with self._lock:
            items = [self.items[k] for k in self.order]
        for it in items:
            if it["bucket"] != "auto_accept" or self.memory.get(it["doc_id"], it["provision_id"]):
                continue
            tags = it["result"]["tags"]
            self.save({"key": it["key"], "editor": "bulk", "final_tags": tags,
                       "actions": [{"term_id": t["term_id"], "action": "accepted"} for t in tags]})
            n += 1
        return n

    def gaps(self) -> list[dict[str, Any]]:
        props = []
        with self._lock:
            items = [self.with_decision(self.items[k]) for k in self.order]
        for it in items:
            d = it.get("decision")
            approved = {n["label"] for n in (d or {}).get("approved_new_terms", [])}
            rejected = set((d or {}).get("rejected_new_terms", []))
            for n in it["result"]["new_terms"]:
                st = "rejected" if n["label"] in rejected else "approved" if n["label"] in approved else "proposed"
                props.append({**n, "provision_id": it["provision_id"], "status": st})
            for n in (d or {}).get("approved_new_terms", []):
                if n["label"] not in {x["label"] for x in it["result"]["new_terms"]}:
                    props.append({**n, "provision_id": it["provision_id"], "status": "approved"})
        return [g for g in cluster_gaps(self.tax, props) if g["approved"] or g["rejected"] < g["count"]]

    def export(self) -> str:
        lines = []
        with self._lock:
            items = [self.with_decision(self.items[k]) for k in self.order]
        for it in items:
            d = it.get("decision")
            if d:
                row = {"provision_id": it["provision_id"], "doc_id": it["doc_id"], "status": "reviewed",
                       "tags": d["final_tags"], "new_terms": d["approved_new_terms"],
                       "abstained": d["abstain_confirmed"], "note": d.get("note", "")}
            else:
                row = {"provision_id": it["provision_id"], "doc_id": it["doc_id"], "status": "first_pass",
                       **{k: it["result"][k] for k in ("tags", "new_terms")},
                       "abstained": it["result"]["abstain"]["abstained"]}
            lines.append(json.dumps(row, ensure_ascii=False))
        return "\n".join(lines) + "\n"


def make_handler(state: EditorState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

        def do_GET(self) -> None:
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path in ("/", "/index.html"):
                    self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
                elif u.path == "/api/state":
                    self._json(state.state())
                elif u.path == "/api/term":
                    t = state.term(q.get("id", ""))
                    self._json(t if t else {"error": "not found"}, 200 if t else 404)
                elif u.path == "/api/search":
                    self._json(state.search(q.get("q", "")))
                elif u.path == "/api/candidates":
                    self._json(state.candidates(q.get("key", "")))
                elif u.path == "/api/shortlist":
                    self._json(state.shortlist(q.get("key", "")))
                elif u.path == "/api/gaps":
                    self._json(state.gaps())
                elif u.path == "/api/export":
                    self._send(200, state.export().encode(), "application/x-ndjson",
                               {"Content-Disposition": "attachment; filename=reviewed_tags.jsonl"})
                else:
                    self._json({"error": "not found"}, 404)
            except KeyError:
                self._json({"error": "unknown provision"}, 404)

        def do_POST(self) -> None:
            u = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if u.path == "/api/decision":
                    self._json(state.save(body))
                elif u.path == "/api/bulk_accept":
                    self._json({"accepted": state.bulk_accept()})
                elif u.path == "/api/tag":
                    if not str(body.get("text", "")).strip():
                        raise ValueError("text is required")
                    body.setdefault("provision_id", f"try-{int(time.time() * 1000)}")
                    body.setdefault("doc_id", "try")
                    self._json(state.tag(body))
                else:
                    self._json({"error": "not found"}, 404)
            except (ValueError, TypeError) as e:
                self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)

    return Handler


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def build_state(a: argparse.Namespace) -> EditorState:
    s = Settings()
    s.editor_memory = a.decisions
    reqs: list[dict[str, Any]] = []
    results: dict[str, dict[str, Any]] = {}
    usage: dict[str, dict[str, Any]] = {}
    if a.run:
        run = Path(a.run)
        info = json.loads((run / "run.json").read_text()) if (run / "run.json").exists() else {}
        data = Path(a.data or info.get("data") or "data/synthetic")
        man = json.loads((data / "manifest.json").read_text())["splits"][a.split]
        s.taxonomy_uri = str(data / man["taxonomy"])
        if not (run / f"{a.split}.results.jsonl").exists():
            done = sorted(p.name.removesuffix(".results.jsonl") for p in run.glob("*.results.jsonl"))
            raise SystemExit(f"{run} has no results for split '{a.split}' (the eval may have been stopped early). "
                             f"Splits in this run: {', '.join(done) or 'none'}. "
                             f"Tag it with: python3 -m evals.run_eval --data {data} --split {a.split} --llm litellm")
        res = {r["provision_id"]: r for r in _read_jsonl(run / f"{a.split}.results.jsonl")}
        reqs = [r for r in _read_jsonl(data / man["provisions"]) if r["provision_id"] in res]
        results = res
        if (run / f"{a.split}.usage.jsonl").exists():
            usage = {u["provision_id"]: u for u in _read_jsonl(run / f"{a.split}.usage.jsonl")}
    elif a.provisions:
        reqs = _read_jsonl(Path(a.provisions))
        if a.results:
            results = {r["provision_id"]: r for r in _read_jsonl(Path(a.results))}
    if a.taxonomy:
        s.taxonomy_uri = a.taxonomy
    offline = a.llm == "offline"
    if offline:
        s.embed_model = ""
    service = Service(s, HeuristicLLM() if offline else None)
    label = "offline stand-in (no model calls)" if offline else f"{s.llm_provider}: {s.model}"
    state = EditorState(s, service, a.decisions, label)
    for r in reqs:
        r.setdefault("doc_id", r.get("doc_id") or "default")
        if r["provision_id"] in results:
            state.add(r, ProvisionResult(**results[r["provision_id"]]).model_dump(), usage.get(r["provision_id"]))
        else:
            state.tag(r)
    return state


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="eval run folder (runs/<timestamp>)")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--data", default="", help="dataset folder with manifest.json (default: from run.json)")
    ap.add_argument("--provisions", help="JSONL of provision requests to review")
    ap.add_argument("--results", help="JSONL of tagger replies for --provisions (tagged on start if omitted)")
    ap.add_argument("--taxonomy", default="", help="taxonomy URI (default: TAXONOMY_URI or the run's split)")
    ap.add_argument("--decisions", default="reviews/decisions.jsonl", help="editor decisions file (EDITOR_MEMORY)")
    ap.add_argument("--llm", choices=["offline", "litellm"], default="offline",
                    help="model for live tagging (litellm = the real client selected by LLM_PROVIDER)")
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address; the console has no login, so keep it on localhost")
    ap.add_argument("--port", type=int, default=8090)
    a = ap.parse_args(argv)
    state = build_state(a)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(state))
    print(f"editor console: http://{a.host}:{a.port}  ({len(state.order)} provisions, decisions -> {a.decisions})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
