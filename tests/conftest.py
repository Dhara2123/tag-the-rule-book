from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.config import Settings  # noqa: E402
from agent.tagger.llm import ChatResult, Usage  # noqa: E402


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("synthetic")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_synthetic.py"), "--out", str(d), "--n", "80"], check=True)
    return d


@pytest.fixture()
def settings(data_dir) -> Settings:
    s = Settings()
    s.taxonomy_uri = str(data_dir / "taxonomy_a.json")
    s.embed_model = ""
    s.cache_dir = str(data_dir / "cache")
    s.escalation_model = ""
    s.calibration_file = ""
    s.editor_memory = ""
    return s


class ScriptedLLM:
    """Returns canned replies; records prompts."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def chat_json(self, model, system, user, max_tokens, temperature):
        self.prompts.append(user)
        text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return ChatResult(text if isinstance(text, str) else json.dumps(text), Usage(100, 50, 0.001, 1), model)

    def embed(self, texts):
        raise NotImplementedError


class OracleLLM(ScriptedLLM):
    """Answers from gold (tests only): perfect tags for tagged provisions, abstain for abstain ones."""

    def __init__(self, gold_by_text, noise=None):
        super().__init__([""])
        self.gold = gold_by_text
        self.noise = noise

    def chat_json(self, model, system, user, max_tokens, temperature):
        text = user.split("PROVISION TEXT:\n", 1)[1].split("\n\nSHORTLIST", 1)[0]
        g = self.gold[text]
        cand_ids = {l.split(" | ")[0] for l in user.split("SHORTLIST (ID | label | parent path | definition):\n", 1)[1].splitlines()}
        obj = {
            "tags": [{"term_id": t["term_id"], "confidence": 0.9, "evidence": t["evidence"]} for t in g["tags"] if t["term_id"] in cand_ids],
            "new_terms": [{"label": n["label_hint"] + " variant", "parent_id": n["parent_id"], "rationale": "r", "evidence": n["evidence"]}
                          for n in g["new_terms"]],
            "abstain": {"abstained": g["abstain"], "reason": "boilerplate" if g["abstain"] else ""},
        }
        if self.noise:
            obj = self.noise(obj)
        self.prompts.append(user)
        return ChatResult(json.dumps(obj), Usage(900, 80, 0.0002, 1), model)

    def embed(self, texts):
        raise NotImplementedError
