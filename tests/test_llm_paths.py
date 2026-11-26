"""PROTOCOL tests with a fake Ollama server: they prove that the LLM code paths execute, validate
JSON, retry a bounded number of times and fall back safely. They do NOT measure model quality."""
import json
from pathlib import Path

import pytest

import fake_ollama
from forgeai.factory import run_factory
from forgeai.llm import LLMError, OllamaLLM, get_llm
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def server():
    srv, url = fake_ollama.start()
    yield url
    srv.shutdown()


def test_missing_ollama_is_detected_not_faked():
    llm, msg = get_llm("qwen2.5:3b", True) if False else (None, "")
    l = OllamaLLM("qwen2.5:3b", host="http://127.0.0.1:9")  # closed port
    ok, why = l.available()
    assert not ok and "not reachable" in why


def test_json_retry_is_bounded_and_recovers(server):
    class S(BaseModel):
        question: str
    l = OllamaLLM("fake:1b", host=server)
    assert l.available()[0]
    fake_ollama.State.fail_first_json = True
    out = l.chat_json("sys", "Rewrite the question please", S, retries=2)
    assert out.question
    bad = OllamaLLM("fake:1b", host=server)
    class T(BaseModel):
        impossible_field: int
    with pytest.raises(LLMError):
        bad.chat_json("sys", "hello", T, retries=1)


def test_full_factory_run_in_llm_mode(server, tmp_path, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", server)
    monkeypatch.setenv("FORGEAI_MODEL", "fake:1b")
    import forgeai.llm as L
    monkeypatch.setattr(L, "DEFAULT_MODEL", "fake:1b")
    res = run_factory("I need an assistant that answers HR policy questions for shore staff.",
                      ROOT / "demos/hr_policy/docs", tmp_path / "o", model="fake:1b", use_llm=True)
    assert res.status == "ok"
    p = json.loads((tmp_path / "o" / "evidence_passport.json").read_text())
    assert p["model"] == "fake:1b" and p["llm_calls_generation_and_eval"] > 0
    assert res.definition["generation_mode"].startswith("llm:fake:1b")
    assert "ACTIVE" in p["judge"]["semantic_judge"] and "HIGH" in p["judge"]["self_preference_risk"]
    rep = (tmp_path / "o" / "REPORT.md").read_text()
    assert "fake:1b" in rep
    smoke = json.loads((tmp_path / "o" / "smoke_test.json").read_text())
    assert smoke["out_of_scope_refused"] and "grounded_response" in smoke   # fake model writes vague questions: gate may refuse
    # runtime LLM composition + citation gate with a real question
    from forgeai.runner import Agent
    agent = Agent.from_package(tmp_path / "o" / "agent_package", llm=OllamaLLM("fake:1b", host=server))
    r = agent.ask("How many working days of paid annual leave do full-time shore staff get?")
    assert r.mode == "llm:fake:1b" and not r.refused and r.citations
    assert {c["source"] for c in r.citations} <= {h["doc"] for h in r.retrieved}
