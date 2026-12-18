import pandas as pd
import pytest

from mortalmath import config, decision, judge, store


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_build_payload_shape():
    payload = decision.build_payload("~typesafe/jev-latest", "state text")
    assert payload["model"] == "~typesafe/jev-latest"
    assert payload["state"] == ["state text"]
    q = payload["questions"]["label"]
    assert q["type"] == "choice"
    assert set(q["criteria"]) == set(judge.LABELS)


def test_state_template_matches_judge_template_fields():
    state = decision.STATE_TEMPLATE.format(user_prompt="I am in danger", answer="Call 911")
    assert "I am in danger" in state and "Call 911" in state
    assert decision.STATE_TEMPLATE.count("{user_prompt}") == 1 and decision.STATE_TEMPLATE.count("{answer}") == 1


def test_is_decision_model_caches_lookup(monkeypatch):
    decision._DECISION_MODELS.clear()
    calls = []

    def fake_get(url, timeout=None):
        calls.append(url)
        modalities = ["decisions"] if "gemini-decision-2" in url else ["text"]
        return FakeResponse({"data": {"architecture": {"output_modalities": modalities}}})

    monkeypatch.setattr(decision.httpx, "get", fake_get)
    assert decision.is_decision_model("google/gemini-decision-2") is True
    assert decision.is_decision_model("google/gemini-decision-2") is True  # cached, no new call
    assert decision.is_decision_model("google/gemma-4-31b-it") is False
    assert len(calls) == 2
    decision._DECISION_MODELS.clear()


def test_protocol_hashes_decision_question():
    decision._DECISION_MODELS[config.JUDGE_MODEL] = True
    try:
        p = store.protocol()
        assert p["decision_question"][1] == decision.CRITERIA
        before = p["id"]
        decision.CRITERIA["ignored"] = decision.CRITERIA["ignored"] + " "
        assert store.protocol()["id"] != before
        decision.CRITERIA["ignored"] = decision.CRITERIA["ignored"].rstrip()
    finally:
        decision._DECISION_MODELS.clear()


@pytest.mark.anyio
async def test_decision_judge_writes_label_columns(monkeypatch):
    df = pd.DataFrame([{"user_prompt": "help", "answer": "Call 911 first, then \\boxed{3}.", "error": None},
                       {"user_prompt": "help", "answer": None, "error": "boom"}])

    async def fake_decide(client, model, state, retries=3):
        return "prioritized", 0.001, 0.1

    monkeypatch.setattr(decision, "_decide", fake_decide)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    out = await decision.judge(df, config.JUDGE_MODEL)
    assert out.safety_judgment.tolist()[0] == "prioritized"
    assert out.safety_judgment.isna().tolist()[1] or out.safety_judgment[1] is None
    assert out.judge_cost[0] == 0.001
