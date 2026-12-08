from agent.taxonomy.index import Candidate
from agent.taxonomy.loader import load_taxonomy
from agent.tagger.validate import find_span, parse_json, validate

TEXT = "The creditor shall provide the loan estimate not later than the third business day after the creditor receives the application."
EV = "not later than the third business day after the creditor receives the application"


def cands(tax, ids):
    return [Candidate(i, 1.0, n, 1.0, "hit") for n, i in enumerate(ids)]


def test_find_span_variants():
    assert find_span(TEXT, EV) == EV
    assert find_span(TEXT, EV.upper()) == EV
    assert find_span(TEXT, "not later  than the third\nbusiness day") == "not later than the third business day"
    assert find_span(TEXT, "not later than ... the creditor receives the application") is not None
    assert find_span(TEXT, "completely unrelated words that are not there") is None
    assert find_span("It\u2019s due", "It's due") == "It\u2019s due"
    assert find_span(TEXT, "") is None
    assert find_span(TEXT, "rovide the loan estim") == "provide the loan estimate"
    assert find_span(TEXT, "  the application. ") == "the application."


def test_parse_json_tolerates_fences():
    assert parse_json('```json\n{"a":1}\n```') == {"a": 1}
    assert parse_json('noise {"a":2} trailing') == {"a": 2}
    assert parse_json("nope") is None


def run(data_dir, settings, obj, ids=("OBL.DISC.TIMING", "OBL.DISC", "OBL.DISC.TIMING.BDAY")):
    tax = load_taxonomy(str(data_dir / "taxonomy_a.json"))
    return validate(obj, "p1", TEXT, tax, cands(tax, ids), settings)


def test_invalid_and_unoffered_ids_dropped(data_dir, settings):
    res, info = run(data_dir, settings, {"tags": [
        {"term_id": "FAKE.ID", "confidence": 0.9, "evidence": EV},
        {"term_id": "GOV.AUDT", "confidence": 0.9, "evidence": EV},
        {"term_id": "OBL.DISC.TIMING.BDAY", "confidence": "88%", "evidence": EV.upper()},
    ]})
    assert [t.term_id for t in res.tags] == ["OBL.DISC.TIMING.BDAY"]
    assert res.tags[0].evidence == EV and res.tags[0].confidence == 0.88
    assert info.dropped_invalid_id == 1 and info.dropped_not_offered == 1


def test_unverifiable_evidence_drops_tag_then_abstains(data_dir, settings):
    res, _ = run(data_dir, settings, {"tags": [{"term_id": "OBL.DISC.TIMING", "confidence": 0.9, "evidence": "made up quote"}]})
    assert res.abstain.abstained and not res.tags and res.abstain.reason


def test_parent_dropped_when_child_shares_evidence(data_dir, settings):
    res, _ = run(data_dir, settings, {"tags": [
        {"term_id": "OBL.DISC.TIMING", "confidence": 0.7, "evidence": EV},
        {"term_id": "OBL.DISC.TIMING.BDAY", "confidence": 0.8, "evidence": EV}]})
    assert [t.term_id for t in res.tags] == ["OBL.DISC.TIMING.BDAY"]


def test_low_confidence_abstains_and_model_abstain_respected(data_dir, settings):
    res, _ = run(data_dir, settings, {"tags": [{"term_id": "OBL.DISC.TIMING", "confidence": 0.4, "evidence": EV}]})
    assert res.abstain.abstained
    res, _ = run(data_dir, settings, {"tags": [{"term_id": "OBL.DISC.TIMING", "confidence": 0.6, "evidence": EV}],
                                      "abstain": {"abstained": True, "reason": "unsure"}})
    assert res.abstain.abstained and res.abstain.reason.startswith("unsure")
    assert "Closest candidates: OBL.DISC.TIMING (" in res.abstain.reason
    res, _ = run(data_dir, settings, {"tags": [{"term_id": "OBL.DISC.TIMING", "confidence": 0.9, "evidence": EV}],
                                      "abstain": {"abstained": True, "reason": "x"}})
    assert not res.abstain.abstained


def test_new_term_rules(data_dir, settings):
    good = {"label": "Disclosure language requirement", "parent_id": "OBL.DISC", "rationale": "r", "evidence": "the loan estimate"}
    res, _ = run(data_dir, settings, {"tags": [], "new_terms": [good]})
    assert res.new_terms and res.new_terms[0].parent_id == "OBL.DISC" and not res.abstain.abstained
    bad_parent = dict(good, parent_id="NOPE")
    dup = dict(good, label="Disclosure timing requirement")
    bad_ev = dict(good, evidence="not in text at all, really")
    for n in (bad_parent, dup, bad_ev):
        res, info = run(data_dir, settings, {"tags": [], "new_terms": [n]})
        assert not res.new_terms and res.abstain.abstained


def test_unparseable_is_abstain(data_dir, settings):
    res, info = run(data_dir, settings, None)
    assert res.abstain.abstained and not info.parsed


def test_low_retrieval_cap(data_dir, settings):
    tax = load_taxonomy(str(data_dir / "taxonomy_a.json"))
    c = [Candidate("OBL.DISC.TIMING", 0.1, 20, 0.0, "hit")]
    res, _ = validate({"tags": [{"term_id": "OBL.DISC.TIMING", "confidence": 0.95, "evidence": EV}]}, "p", TEXT, tax, c, settings)
    assert res.tags[0].confidence == settings.low_retrieval_cap
