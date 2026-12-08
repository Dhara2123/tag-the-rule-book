from agent.schema import ProvisionResult, Tag
from agent.taxonomy.loader import load_taxonomy
from evals import metrics as M


def result(pid, tags, abstain=False):
    return ProvisionResult(provision_id=pid, tags=[Tag(term_id=t, confidence=c, evidence="x") for t, c in tags],
                           abstain={"abstained": abstain, "reason": "r" if abstain else ""})


def test_partial_credit_parent_child(data_dir):
    tax = load_taxonomy(str(data_dir / "taxonomy_a.json"))
    assert M.match_credit(tax, ["OBL.DISC.TIMING"], ["OBL.DISC.TIMING"]) == (1.0, 1.0)
    assert M.match_credit(tax, ["OBL.DISC.TIMING"], ["OBL.DISC.TIMING.BDAY"])[0] == 0.5
    assert M.match_credit(tax, ["OBL.DISC"], ["OBL.DISC.TIMING.BDAY"])[0] == 0.0
    assert M.match_credit(tax, ["GOV.AUDT"], ["OBL.DISC.TIMING"])[0] == 0.0


def test_tag_accuracy_and_honesty(data_dir):
    tax = load_taxonomy(str(data_dir / "taxonomy_a.json"))
    gold = {"1": {"tags": [{"term_id": "OBL.DISC.TIMING"}], "new_terms": [], "abstain": False},
            "2": {"tags": [], "new_terms": [], "abstain": True}}
    preds = {"1": result("1", [("OBL.DISC.TIMING", 0.9)]), "2": result("2", [], abstain=True)}
    acc = M.tag_accuracy(tax, preds, gold)
    assert acc["f1"] == 1.0 and acc["macro_f1"] == 1.0
    h = M.honesty(tax, preds, gold)
    assert h["abstain_precision"] == 1.0 and h["abstain_recall"] == 1.0 and h["confident_wrong_rate"] == 0.0
    wrong = {"1": result("1", [("GOV.AUDT", 0.95)]), "2": result("2", [("GOV.AUDT", 0.9)])}
    h = M.honesty(tax, wrong, gold)
    assert h["confident_wrong_rate"] == 1.0 and h["answered_on_abstain_gold"] == 1 and h["ece"] > 0.8


def test_grounding_flags_bad_evidence(data_dir):
    tax = load_taxonomy(str(data_dir / "taxonomy_a.json"))
    preds = {"1": ProvisionResult(provision_id="1", tags=[Tag(term_id="OBL.DISC.TIMING", confidence=0.9, evidence="not here")])}
    g = M.grounding(tax, preds, {"1": "some text"}, {"1": preds["1"].model_dump_json()})
    assert g["verbatim_evidence_rate"] == 0.0 and g["valid_term_id_rate"] == 1.0 and g["valid_json_rate"] == 1.0
