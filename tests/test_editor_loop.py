import json
import threading
import urllib.request
from argparse import Namespace
from http.server import ThreadingHTTPServer

import pytest

from agent.gaps import cluster_gaps
from agent.memory import EditorMemory, get_memory
from agent.schema import ProvisionRequest
from agent.service import Service
from agent.tagger import calibration
from agent.tagger.pipeline import Tagger
from agent.taxonomy.loader import load_taxonomy
from agent.schema import ProvisionResult
from editor import calibrate as ecal
from editor.server import build_state, make_handler
from evals import metrics as M

from .conftest import ScriptedLLM

TEXT = "The creditor shall provide the loan estimate not later than the third business day after the creditor receives the application."
EV = "not later than the third business day after the creditor receives the application"
SIMILAR = "The lender shall provide the loan estimate not later than the third business day after the lender receives the application."


def decision(**kw):
    rec = {"doc_id": "d0", "provision_id": "p0", "text": TEXT, "heading_path": ["Disclosure"], "taxonomy": "",
           "final_tags": [], "rejected_tags": [], "approved_new_terms": [], "rejected_new_terms": [],
           "abstain_confirmed": False}
    rec.update(kw)
    return rec


def test_editor_effort_measures_bulk_accept_share_and_precision(data_dir):
    tax = load_taxonomy(str(data_dir / "taxonomy_a.json"))
    child = next(t for t in tax.terms if tax.parent(t))
    parent = tax.parent(child)
    other = next(t for t in tax.terms if tax.relation(t, child) not in ("exact", "parent_child"))

    def res(tags, abstain=False, new=False):
        return ProvisionResult.model_validate({
            "provision_id": "x", "tags": [{"term_id": t, "confidence": c, "evidence": "e"} for t, c in tags],
            "new_terms": [{"label": "L", "parent_id": parent, "rationale": "r", "evidence": "e"}] if new else [],
            "abstain": {"abstained": abstain, "reason": "r" if abstain else ""}})

    gold = {p: {"tags": [{"term_id": child}], "new_terms": []} for p in "abcde"}
    preds = {"a": res([(child, 0.95)]), "b": res([(parent, 0.85)]), "c": res([(other, 0.65)]),
             "d": res([(child, 0.95)], new=True), "e": res([], abstain=True)}
    eff = M.editor_effort(tax, preds, gold, (0.6, 0.8, 0.9), target_precision=0.7)
    r6, r8, r9 = eff["rows"]
    assert (r6["provisions"], r6["precision"], r6["fully_correct"]) == (3, pytest.approx(0.5), pytest.approx(1 / 3))
    assert (r8["provisions"], r8["precision"]) == (2, pytest.approx(0.75))
    assert (r9["provisions"], r9["precision"], r9["share"]) == (1, 1.0, pytest.approx(0.2))
    assert eff["recommended"] == 0.8


def test_calibration_fit_is_monotone_and_shrinks_overconfidence():
    pts = [(0.9, 0.0)] * 6 + [(0.9, 1.0)] * 4 + [(0.6, 0.0)] * 8 + [(0.6, 1.0)] * 2
    cal = calibration.fit(pts, min_bin=3)
    assert cal(0.9) == pytest.approx(0.4, abs=0.05)
    assert cal(0.6) <= cal(0.9)
    xs = [i / 20 for i in range(21)]
    ys = [cal(x) for x in xs]
    assert all(b >= a - 1e-9 for a, b in zip(ys, ys[1:]))


def test_calibration_applied_in_validator(data_dir, settings, tmp_path):
    f = tmp_path / "cal.json"
    f.write_text(json.dumps({"x": [0.0, 1.0], "y": [0.0, 0.4]}))
    settings.calibration_file = str(f)
    ok = {"tags": [{"term_id": "OBL.DISC.TIMING", "confidence": 0.9, "evidence": EV}], "new_terms": [],
          "abstain": {"abstained": False, "reason": ""}}
    out = Tagger(settings, ScriptedLLM([ok])).tag(ProvisionRequest(provision_id="p", text=TEXT, heading_path=["Disclosure"]))
    # thresholds use the model's 0.9, the reply reports the calibrated 0.36
    assert not out.result.abstain.abstained and out.result.tags[0].confidence == 0.36


def test_precedents_feed_shortlist_prompt_and_reject_cap(data_dir, settings, tmp_path):
    mem_path = tmp_path / "decisions.jsonl"
    EditorMemory(str(mem_path)).record(decision(final_tags=[{"term_id": "OBL.DISC.TIMING.BDAY", "evidence": EV}],
                                                rejected_tags=["OBL.DISC.TIMING"]))
    settings.editor_memory = str(mem_path)
    reply = {"tags": [{"term_id": "OBL.DISC.TIMING", "confidence": 0.9, "evidence": "shall provide the loan estimate"},
                      {"term_id": "OBL.DISC.TIMING.BDAY", "confidence": 0.85, "evidence": "not later than the third business day"}],
             "new_terms": [], "abstain": {"abstained": False, "reason": ""}}
    llm = ScriptedLLM([reply])
    out = Tagger(settings, llm).tag(ProvisionRequest(provision_id="p1", doc_id="d1", text=SIMILAR, heading_path=["Disclosure"]))
    prompt = llm.prompts[0]
    assert "EDITOR PRECEDENTS" in prompt and "accepted: OBL.DISC.TIMING.BDAY" in prompt and "rejected: OBL.DISC.TIMING" in prompt
    assert prompt.index("EDITOR PRECEDENTS") < prompt.index("PROVISION TEXT")
    assert "OBL.DISC.TIMING.BDAY" in out.meta["shortlist"] and out.meta["precedents"] == ["p0"]
    tags = {t.term_id: t.confidence for t in out.result.tags}
    assert tags["OBL.DISC.TIMING.BDAY"] == 0.85 and tags["OBL.DISC.TIMING"] == 0.4  # editor rejected it before


def test_no_memory_means_no_precedent_block(settings):
    llm = ScriptedLLM([{"tags": [], "new_terms": [], "abstain": {"abstained": True, "reason": "x"}}])
    Tagger(settings, llm).tag(ProvisionRequest(provision_id="p", text=TEXT))
    assert "EDITOR PRECEDENTS" not in llm.prompts[0]


def test_approved_new_term_label_reused_across_documents(data_dir, settings, tmp_path):
    mem_path = tmp_path / "d.jsonl"
    get_memory(str(mem_path)).record(decision(approved_new_terms=[
        {"label": "Disclosure language requirement", "parent_id": "OBL.DISC", "rationale": "r", "evidence": "the loan estimate"}]))
    settings.editor_memory = str(mem_path)
    nt = {"tags": [], "new_terms": [{"label": "Language requirement disclosure", "parent_id": "OBL.DISC", "rationale": "r",
                                     "evidence": "in a foreign tongue"}], "abstain": {"abstained": False, "reason": ""}}
    svc = Service(settings, ScriptedLLM([nt]))
    r = svc.handle({"provision_id": "x", "doc_id": "other-doc", "text": "The creditor shall provide the loan estimate in a foreign tongue."})
    assert r["new_terms"][0]["label"] == "Disclosure language requirement"


def test_gap_clusters(data_dir):
    tax = load_taxonomy(str(data_dir / "taxonomy_a.json"))
    props = [
        {"provision_id": "a", "label": "Disclosure language requirement", "parent_id": "OBL.DISC", "rationale": "", "evidence": "in Spanish"},
        {"provision_id": "b", "label": "Language of disclosure requirement", "parent_id": "OBL.DISC", "rationale": "", "evidence": "in Spanish"},
        {"provision_id": "c", "label": "Something else entirely", "parent_id": "OBL.DISC", "rationale": "", "evidence": "board approval", "status": "approved"},
        {"provision_id": "d", "label": "Bad parent", "parent_id": "NOPE", "rationale": "", "evidence": "x"},
    ]
    gaps = cluster_gaps(tax, props)
    assert len(gaps) == 2 and gaps[0]["approved"] == 1 and gaps[1]["count"] == 2


def test_editor_calibration_points(data_dir):
    tax = load_taxonomy(str(data_dir / "taxonomy_a.json"))
    recs = [decision(final_tags=[{"term_id": "OBL.DISC.TIMING.BDAY", "evidence": EV}],
                     model_tags=[{"term_id": "OBL.DISC.TIMING.BDAY", "confidence": 0.9},
                                 {"term_id": "OBL.DISC.TIMING", "confidence": 0.7},
                                 {"term_id": "GOV.AUDT", "confidence": 0.6}])]
    assert sorted(ecal.points(recs, tax)) == [(0.6, 0.0), (0.7, 0.5), (0.9, 1.0)]


@pytest.fixture()
def console(data_dir, tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    reqs = [json.loads(l) for l in (data_dir / "dev.provisions.jsonl").read_text().splitlines()[:4]]
    first = {"provision_id": reqs[0]["provision_id"], "tags": [], "new_terms": [],
             "abstain": {"abstained": True, "reason": "unsure"}}
    rest = [{"provision_id": r["provision_id"], "tags": [], "new_terms": [], "abstain": {"abstained": True, "reason": "x"}}
            for r in reqs[1:]]
    (run / "dev.results.jsonl").write_text("\n".join(json.dumps(x) for x in [first] + rest) + "\n")
    (run / "run.json").write_text(json.dumps({"data": str(data_dir)}))
    monkeypatch.setenv("EMBED_MODEL", "")
    state = build_state(Namespace(run=str(run), split="dev", data="", provisions=None, results=None, taxonomy="",
                                  decisions=str(tmp_path / "decisions.jsonl"), llm="offline"))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", state, reqs
    srv.shutdown()


def _call(url, body=None):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_console_review_flow(console):
    base, state, reqs = console
    code, st = _call(base + "/api/state")
    assert code == 200 and st["stats"]["total"] == 4 and st["items"][0]["bucket"] == "abstain"
    key, text = st["items"][0]["key"], st["items"][0]["text"]
    code, cands = _call(base + "/api/candidates?key=" + urllib.parse.quote(key))
    assert code == 200 and cands
    code, hits = _call(base + "/api/search?q=disclosure")
    assert code == 200 and hits
    code, err = _call(base + "/api/decision", {"key": key, "final_tags": [{"term_id": "FAKE.ID", "evidence": text[:20]}]})
    assert code == 400 and "unknown term ID" in err["error"]
    code, err = _call(base + "/api/decision", {"key": key, "final_tags": [{"term_id": cands[0]["id"], "evidence": "not in the text at all"}]})
    assert code == 400
    code, item = _call(base + "/api/decision", {"key": key, "final_tags": [{"term_id": cands[0]["id"], "evidence": text[:40]}],
                                                "actions": [{"term_id": cands[0]["id"], "action": "added"}]})
    assert code == 200 and item["decision"]["final_tags"][0]["term_id"] == cands[0]["id"]
    assert len(state.memory) == 1
    code, st = _call(base + "/api/state")
    assert st["stats"]["reviewed"] == 1 and st["stats"]["actions"]["added"] == 1
    assert st["stats"]["auto_accept_threshold"] == state.s.auto_accept_threshold
    assert st["stats"]["bulk_acceptable"] == st["stats"]["buckets"].get("auto_accept", 0)
    code, tagged = _call(base + "/api/tag", {"text": reqs[0]["text"], "heading_path": reqs[0]["heading_path"], "doc_id": "new-doc"})
    assert code == 200 and tagged["precedents"] == [reqs[0]["provision_id"]]
    with urllib.request.urlopen(base + "/api/export") as r:
        rows = [json.loads(l) for l in r.read().decode().splitlines()]
    assert rows[0]["status"] == "reviewed" and len(rows) == 5
    code, _ = _call(base + "/api/gaps")
    assert code == 200
    code, sl = _call(base + "/api/shortlist?key=" + urllib.parse.quote(key))
    assert code == 200 and 0 < len(sl["candidates"]) <= 45 + len(sl["precedents"]) * 5
    assert sl["reviewed"] and sl["taxonomy"]["terms"] > 0 and sl["query_words"]
    assert sum(sl["counts"].values()) == len(sl["candidates"])
    assert all(c["provision_id"] != st["items"][0]["provision_id"] for c in sl["precedents"])
    kept = {t["term_id"] for t in item["decision"]["final_tags"]}
    assert kept == {c["term_id"] for c in sl["candidates"] if c["editor_kept"]} | {m["term_id"] for m in sl["missing"]}
    code, _ = _call(base + "/api/shortlist?key=nope")
    assert code == 404
