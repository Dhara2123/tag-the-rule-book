from __future__ import annotations

import json

import pytest

from agent.config import Settings
from agent.tagger import llm as L

CONVERSE_REPLY = {"output": {"message": {"content": [{"text": '{"tags": []}'}]}},
                  "usage": {"inputTokens": 1200, "outputTokens": 40}}


@pytest.fixture()
def bedrock_settings(monkeypatch) -> Settings:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    s = Settings()
    s.aip_token_endpoint = "https://aip.example/v1/bedrock/token"
    s.aip_workspace_id = "WS1"
    s.aip_account = "123456789012"
    s.esso_token = "esso-abc"
    return s


def test_provider_selects_client_and_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    monkeypatch.delenv("BEDROCK_MODEL", raising=False)
    s = Settings()
    assert s.model == "us.anthropic.claude-sonnet-4-6"
    assert isinstance(L.make_llm(s), L.BedrockClient)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    assert isinstance(L.make_llm(Settings()), L.LiteLLMClient)
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(ValueError):
        L.make_llm(Settings())


def test_mints_key_once_and_calls_converse(monkeypatch, bedrock_settings):
    calls = []

    def fake_post(url, payload, bearer, timeout):
        calls.append((url, payload, bearer))
        if url.endswith("/bedrock/token"):
            return 200, json.dumps({"token": "minted-key", "expires_in": 3600})
        return 200, json.dumps(CONVERSE_REPLY)

    monkeypatch.setattr(L, "_post_json", fake_post)
    c = L.BedrockClient(bedrock_settings)
    r1 = c.chat_json("us.anthropic.claude-sonnet-4-6", "sys", "user", 700, 0.0)
    c.chat_json("us.anthropic.claude-sonnet-4-6", "sys", "user", 700, 0.0)

    token_calls = [x for x in calls if x[0].endswith("/bedrock/token")]
    assert len(token_calls) == 1
    assert token_calls[0][1] == {"account": "123456789012", "region": "us-east-1", "workspace_id": "WS1"}
    assert token_calls[0][2] == "esso-abc"
    url, body, bearer = calls[1]
    assert url == "https://bedrock-runtime.us-east-1.amazonaws.com/model/us.anthropic.claude-sonnet-4-6/converse"
    assert bearer == "minted-key"
    assert body["inferenceConfig"] == {"maxTokens": 700, "temperature": 0.0}
    assert body["system"] == [{"text": "sys"}] and body["messages"][0]["content"] == [{"text": "user"}]
    assert r1.text == '{"tags": []}'
    assert (r1.usage.prompt_tokens, r1.usage.completion_tokens, r1.usage.calls) == (1200, 40, 1)


def test_env_key_skips_minting(monkeypatch, bedrock_settings):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-key")
    seen = []
    monkeypatch.setattr(L, "_post_json", lambda url, p, bearer, t: (seen.append((url, bearer)), (200, json.dumps(CONVERSE_REPLY)))[1])
    L.BedrockClient(bedrock_settings).chat_json("m:1", "s", "u", 10, 0.0)
    assert seen == [("https://bedrock-runtime.us-east-1.amazonaws.com/model/m%3A1/converse", "env-key")]


def test_token_endpoint_error_is_raised(monkeypatch, bedrock_settings):
    monkeypatch.setattr(L, "_post_json", lambda *a: (401, '{"error": "expired"}'))
    with pytest.raises(RuntimeError, match="401"):
        L.BedrockClient(bedrock_settings).chat_json("m", "s", "u", 10, 0.0)


def test_missing_esso_token_is_reported(bedrock_settings):
    bedrock_settings.esso_token = ""
    with pytest.raises(RuntimeError, match="ESSO_TOKEN"):
        L.BedrockClient(bedrock_settings).chat_json("m", "s", "u", 10, 0.0)


def test_no_key_falls_back_to_iam_via_boto3(bedrock_settings):
    bedrock_settings.aip_token_endpoint = ""

    class FakeBoto:
        def converse(self, **kw):
            self.kw = kw
            return CONVERSE_REPLY

    c = L.BedrockClient(bedrock_settings)
    c._boto = FakeBoto()
    r = c.chat_json("m", "s", "u", 10, 0.0)
    assert c._boto.kw["modelId"] == "m" and r.usage.prompt_tokens == 1200
