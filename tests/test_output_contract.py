"""The reply contract holds whatever the model returns: strict keys, real IDs, verbatim evidence, reasoned abstains."""
import json
import random

from agent.schema import ProvisionRequest, ProvisionResult
from agent.service import Service
from agent.tagger.pipeline import Tagger
from agent.taxonomy.loader import load_taxonomy

from .conftest import ScriptedLLM

TEXT = ("The creditor shall provide the consumer with the loan estimate not later than the third business day after "
        "the creditor receives the consumer\u2019s written application, and shall retain a copy for 3 years.")


def check_contract(reply: dict, text: str, tax) -> None:
    assert set(reply) == {"provision_id", "tags", "new_terms", "abstain"}
    r = ProvisionResult.model_validate(reply)
    for t in r.tags:
        assert t.term_id in tax.terms, t.term_id
        assert t.evidence and t.evidence in text, t.evidence
        assert 0.0 <= t.confidence <= 1.0
    for n in r.new_terms:
        assert n.parent_id in tax.terms and n.label.strip() and n.rationale.strip()
        assert n.evidence and n.evidence in text
    assert set(r.abstain.model_dump()) == {"abstained", "reason"}
    if r.abstain.abstained:
        assert r.abstain.reason.strip() and not r.tags and not r.new_terms
    else:
        assert r.abstain.reason == "" and (r.tags or r.new_terms)


def _random_reply(rng: random.Random, ids: list[str]) -> object:
    words = TEXT.split()

    def evidence():
        i = rng.randrange(len(words))
        span = " ".join(words[i : i + rng.randint(1, 12)])
        return rng.choice([span, span.upper(), span.replace(" ", "  "), "..." + span, span + " ... retain a copy",
                           "a paraphrase that is not in the text", "", None, 42, TEXT.replace("\u2019", "'")])

    def term_id():
        tid = rng.choice(ids)
        return rng.choice([tid, tid.lower(), f" {tid} ", tid + ".X", "MADE.UP.ID", "", None, 7])

    def conf():
        return rng.choice([0.95, 0.5, 0.2, 1.7, -0.3, "85%", "0.7", "high", None, 120])

    tags = [rng.choice([{"term_id": term_id(), "confidence": conf(), "evidence": evidence()}, "junk", None, []])
            for _ in range(rng.randint(0, 6))]
    news = [rng.choice([{"label": rng.choice(["Copy retention requirement", "", "x" * 300, None]),
                         "parent_id": term_id(), "rationale": rng.choice(["why", "", None]), "evidence": evidence()},
                        "junk"]) for _ in range(rng.randint(0, 3))]
    obj = {"tags": rng.choice([tags, None, "tags", {}]), "new_terms": rng.choice([news, None, "x"]),
           "abstain": rng.choice([{"abstained": rng.random() < 0.3, "reason": rng.choice(["unsure", "", None])},
                                  True, False, "maybe", None])}
    if rng.random() < 0.1:
        obj["extra_key"] = "should never reach the reply"
    text = json.dumps(obj)
    return rng.choice([obj, obj, obj, "```json\n" + text + "\n```", "Sure! " + text, text[: len(text) // 2], "", "null", "[]"])


def test_contract_holds_for_hundreds_of_adversarial_model_replies(data_dir, settings):
    tax = load_taxonomy(settings.taxonomy_uri)
    rng = random.Random(1234)
    ids = list(tax.terms)
    outcomes = {"tags": 0, "new_terms": 0, "abstain": 0}
    for i in range(400):
        reply = _random_reply(rng, ids)
        llm = ScriptedLLM([reply])
        out = Tagger(settings, llm).tag(ProvisionRequest(provision_id=f"p{i}", text=TEXT, heading_path=["Disclosure"]))
        d = out.result.model_dump()
        check_contract(d, TEXT, tax)
        assert json.loads(json.dumps(d)) == d
        outcomes["abstain" if d["abstain"]["abstained"] else "tags" if d["tags"] else "new_terms"] += 1
    assert all(v > 0 for v in outcomes.values()), outcomes  # the fuzzing reaches every branch


def test_contract_holds_for_bad_requests(settings):
    tax = load_taxonomy(settings.taxonomy_uri)
    svc = Service(settings, ScriptedLLM(["not json"]))
    for payload in [{}, {"text": ""}, {"text": None}, {"nonsense": 1}, "not json", "[1,2]", 42, None,
                    {"text": "x" * 5}, {"provision_id": 9, "text": TEXT, "heading_path": 5},
                    {"input": "plain text provision about the loan estimate delivery timing"}]:
        reply = svc.handle(payload)
        assert set(reply) == {"provision_id", "tags", "new_terms", "abstain"}
        assert reply["abstain"]["abstained"] and reply["abstain"]["reason"]
        check_contract(reply, TEXT, tax)
