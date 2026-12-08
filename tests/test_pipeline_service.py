import json

import pytest

from agent.schema import ProvisionRequest, ProvisionResult
from agent.service import Service
from agent.tagger.pipeline import Tagger
from evals import metrics as M
from evals.run_eval import load_split, run_split, score
from agent.taxonomy.loader import load_taxonomy

from .conftest import OracleLLM, ScriptedLLM


def test_strict_schema_rejects_extra_keys():
    with pytest.raises(Exception):
        ProvisionResult(provision_id="x", tags=[], extra=1)
    out = ProvisionResult.abstained("x", "why").model_dump()
    assert set(out) == {"provision_id", "tags", "new_terms", "abstain"}


def test_oracle_end_to_end_scores_high_on_both_taxonomies(data_dir, settings):
    for split in ("dev", "surprise"):
        reqs, gold, uri = load_split(data_dir, split)
        gold_by_text = {r["text"]: gold[r["provision_id"]] for r in reqs}
        settings.taxonomy_uri = uri
        tagger = Tagger(settings, OracleLLM(gold_by_text))
        outcomes = run_split(tagger, reqs, uri, workers=4)
        m = score(load_taxonomy(uri), reqs, gold, outcomes)
        assert m["valid_json_rate"] == 1.0 and m["valid_term_id_rate"] == 1.0 and m["verbatim_evidence_rate"] == 1.0
        assert m["f1"] > 0.8, (split, m["f1"])
        assert m["new_term_recall"] > 0.5
        assert m["errors"] == 0
        assert m["llm_calls_per_provision"] <= 1.0


def test_garbage_model_output_never_breaks_contract(data_dir, settings):
    tagger = Tagger(settings, ScriptedLLM(["I am not JSON at all"]))
    out = tagger.tag(ProvisionRequest(provision_id="p", text="The creditor shall provide the loan estimate to the consumer."))
    assert out.result.abstain.abstained
    assert out.usage.calls == 2  # one repair attempt, no more


def test_repair_retry_recovers(data_dir, settings):
    text = "The creditor shall provide the consumer with the loan estimate in writing in a form that the consumer may keep."
    good = {"tags": [{"term_id": "OBL.DISC.FORM", "confidence": 0.9, "evidence": "in writing in a form that the consumer may keep"}],
            "new_terms": [], "abstain": {"abstained": False, "reason": ""}}
    tagger = Tagger(settings, ScriptedLLM(["oops", good]))
    out = tagger.tag(ProvisionRequest(provision_id="p", text=text, heading_path=["Disclosure"]))
    assert [t.term_id for t in out.result.tags] == ["OBL.DISC.FORM"]


def test_invented_ids_are_dropped(data_dir, settings):
    bad = {"tags": [{"term_id": "OBL.MADE.UP", "confidence": 0.99, "evidence": "the loan estimate"}], "new_terms": [], "abstain": {"abstained": False, "reason": ""}}
    out = Tagger(settings, ScriptedLLM([bad])).tag(ProvisionRequest(provision_id="p", text="The creditor shall provide the loan estimate to the consumer."))
    assert not out.result.tags and out.result.abstain.abstained


def test_cascade_escalates_on_low_confidence(data_dir, settings):
    settings.model, settings.escalation_model = "small", "big"
    text = "The creditor shall provide the consumer with the loan estimate in writing in a form that the consumer may keep."
    ev = "in writing in a form that the consumer may keep"
    low = {"tags": [{"term_id": "OBL.DISC.FORM", "confidence": 0.5, "evidence": ev}], "new_terms": [], "abstain": {"abstained": False, "reason": ""}}
    high = {"tags": [{"term_id": "OBL.DISC.FORM", "confidence": 0.9, "evidence": ev}], "new_terms": [], "abstain": {"abstained": False, "reason": ""}}
    llm = ScriptedLLM([low, high])
    out = Tagger(settings, llm).tag(ProvisionRequest(provision_id="p", text=text, heading_path=["Disclosure"]))
    assert out.meta["escalated"] and out.result.tags[0].confidence == 0.9 and out.usage.calls == 2


def test_empty_provision_skips_llm(settings):
    llm = ScriptedLLM(["{}"])
    out = Tagger(settings, llm).tag(ProvisionRequest(provision_id="p", text="[Reserved]"))
    assert out.result.abstain.abstained and not llm.prompts


def test_service_sessions_payloads_and_new_term_canonicalisation(data_dir, settings):
    nt = lambda label: {"tags": [], "new_terms": [{"label": label, "parent_id": "OBL.DISC", "rationale": "r", "evidence": "in a foreign tongue"}],
                        "abstain": {"abstained": False, "reason": ""}}
    llm = ScriptedLLM([nt("Disclosure language requirement"), nt("Language requirement for disclosure")])
    svc = Service(settings, llm)
    p = {"provision_id": "a", "text": "The creditor shall provide the loan estimate in a foreign tongue.", "heading_path": "Part > Disclosure"}
    r1 = svc.handle(p, session_id="doc-1")
    r2 = svc.handle({**p, "provision_id": "b"}, session_id="doc-1")
    assert r1["new_terms"][0]["label"] == r2["new_terms"][0]["label"] == "Disclosure language requirement"
    assert "PREVIOUS PROVISION (context only): The creditor shall provide" in llm.prompts[1]
    r3 = svc.handle(json.dumps({"input": p}), session_id="doc-2")
    assert r3["provision_id"] == "a"
    bad = svc.handle({"nonsense": 1})
    assert bad["abstain"]["abstained"] and set(bad) == {"provision_id", "tags", "new_terms", "abstain"}
    assert svc.handle("not json")["abstain"]["abstained"]
