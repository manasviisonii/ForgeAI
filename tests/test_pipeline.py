import json
from pathlib import Path

import pytest

from forgeai.factory import run_factory
from forgeai.judge import HybridJudge
from forgeai.runner import AgentResponse
from forgeai.schemas import EvalCase

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------- requirement 9: tool minimality
def test_hr_agent_gets_no_calculator_weather_or_csv(demo_results):
    names = [t["name"] for t in demo_results["hr"].definition["tools"]]
    assert names == []
    assert not {"calculator", "weather", "csv_lookup"} & set(names)


def test_procurement_gets_only_needed_tools(demo_results):
    names = {t["name"] for t in demo_results["procurement"].definition["tools"]}
    assert names == {"csv_lookup", "calculator"}
    assert "weather" not in names and "current_date" not in names


# ---------------------------------------------------- requirement 4: eval set
@pytest.mark.parametrize("key", ["hr", "procurement"])
def test_eval_set_size_categories_and_provenance(demo_results, key):
    res = demo_results[key]
    cases = json.loads((res.out_dir / "eval_set.json").read_text())
    assert len(cases) >= 20
    cats = {c["category"] for c in cases}
    assert {"grounded", "paraphrase", "ambiguous", "multi_doc", "out_of_scope"} <= cats
    for c in cases:
        p = c["provenance"]
        assert p["generator"] and p["prompt_template"] and p["prompt_sha256"] and "ground_truth_origin" in p
        if not c["should_refuse"]:
            assert c["expected_facts"] and c["expected_sources"] and p["source_refs"]
        if c["category"] == "multi_doc":
            assert len(set(c["expected_sources"])) == 2
    assert {c["split"] for c in cases} == {"dev", "heldout"}


@pytest.mark.parametrize("key", ["hr", "procurement"])
def test_ground_truth_comes_from_source_documents(demo_results, key):
    res = demo_results[key]
    kn = res.package_dir / "knowledge"
    from forgeai.documents import load_folder
    docs, _ = load_folder(kn)
    text = {d.name: " ".join(t for _, t in d.pages) for d in docs}
    norm = lambda s: " ".join(s.split())
    for c in json.loads((res.out_dir / "eval_set.json").read_text()):
        for ref in c["provenance"]["source_refs"]:
            assert norm(ref["sentence"]) in norm(text[ref["doc"]]).replace("\n", " ")


# ------------------------------------------------------- requirement 6: loop
@pytest.mark.parametrize("key", ["hr", "procurement"])
def test_optimizer_bounded_logged_and_same_eval_set(demo_results, key):
    res = demo_results[key]
    log = res.iteration_log
    assert len(log) <= 3 and len(res.scorecards) <= 4
    assert len({s["overall"]["total"] for s in res.scorecards}) == 1       # SAME eval set every iteration
    for rec in log:
        for ch in rec["changes"]:
            assert {"field", "before", "after", "rationale", "targets", "category"} <= set(ch)
            assert ch["category"] in ("retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal")
        if rec["decision"] != "none":
            assert "score_before" in rec and "score_after" in rec


@pytest.mark.parametrize("key", ["hr", "procurement"])
def test_every_final_failure_is_categorised(demo_results, key):
    res = demo_results[key]
    fails = json.loads((res.out_dir / "failures_final.json").read_text())
    final = json.loads((res.out_dir / "final_scorecard.json").read_text())
    assert len(fails) == final["overall"]["total"] - final["overall"]["passed"]
    assert all(f["category"] in ("retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal") for f in fails)


@pytest.mark.parametrize("key", ["hr", "procurement"])
def test_artifacts_persisted_and_smoke_test_passed(demo_results, key):
    o = demo_results[key].out_dir
    for f in ["requirements.json", "groundability_report.json", "eval_set.json", "iteration_log.json", "final_scorecard.json",
              "REPORT.md", "evidence_passport.json", "smoke_test.json", "agent_package.zip", "agent_package/agent.json"]:
        assert (o / f).exists(), f
    assert list((o / "iterations").glob("0_baseline/results.json"))
    s = json.loads((o / "smoke_test.json").read_text())
    assert s["grounded_has_citation"] and s["out_of_scope_refused"]
    rep = (o / "REPORT.md").read_text()
    assert "NO local LLM" in rep and "synthetic" in rep and "unknown" in rep.lower()


def test_report_does_not_claim_llm_when_none_used(demo_results):
    p = json.loads((demo_results["hr"].out_dir / "evidence_passport.json").read_text())
    assert p["model"] is None and p["llm_calls_generation_and_eval"] == 0
    assert "NOT ACTIVE" in p["judge"]["semantic_judge"]


# ------------------------------------------------------------- requirement 5
def _resp(answer, refused=False, cites=("leave_policy.md",), retrieved_text="Employees get 24 working days of leave."):
    return AgentResponse("q", answer, refused, None if not refused else "coverage",
                         [{"source": c, "page": 1, "quote": answer} for c in cites],
                         [{"id": "x", "doc": "leave_policy.md", "page": 1, "score": .5, "text": retrieved_text}])


def _case(**kw):
    base = dict(id="T-1", category="grounded", question="q", should_refuse=False,
                expected_facts=[{"type": "numeric", "num": "24", "unit": "day", "text": "24 working days"}],
                expected_sources=["leave_policy.md"], provenance={})
    base.update(kw)
    return EvalCase(**base)


def test_judge_deterministic_checks():
    j = HybridJudge()
    assert j.judge(_case(), _resp("You get 24 working days.")).passed
    assert not j.judge(_case(), _resp("You get 25 working days.")).passed            # wrong number
    assert not j.judge(_case(), _resp("You get 24 working days.", cites=("other.md",))).passed  # wrong/uncited source
    v = j.judge(_case(), _resp("You get 24 working days and 99 bonus days."))        # hallucinated number
    assert not v.passed and v.numbers_grounded is False
    assert not j.judge(_case(), _resp("I can't answer", refused=True, cites=())).passed   # wrong refusal
    oos = _case(should_refuse=True, expected_facts=[], expected_sources=[], category="out_of_scope")
    assert j.judge(oos, _resp("I can't", refused=True, cites=())).passed
    assert not j.judge(oos, _resp("Paris is the capital")).passed


def test_judge_reports_lexical_mode_without_llm():
    d = HybridJudge().describe()
    assert d["mode"] == "deterministic_only" and "NOT ACTIVE" in d["semantic_judge"]


# --------------------------------------------- unseen folder, no code changes
def test_unseen_brief_and_folder_end_to_end(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "greenhouse_guide.md").write_text(
        "# Greenhouse Care\n\n## Watering\nTomato plants must be watered every 2 days in summer. Seedlings need watering at least 3 times per week. "
        "Water temperature must stay between 15 and 22 degrees.\n\n## Fertiliser\nApply liquid fertiliser every 14 days during the growing season. "
        "Do not fertilise within 7 days of harvest. A single dose is limited to 30 ml per 10 litres of water.\n\n## Pests\nAphid outbreaks must be reported within 24 hours. "
        "Sticky traps should be replaced every 21 days. The maximum permitted trap density is 4 traps per square metre.\n")
    (docs / "harvest_rules.txt").write_text(
        "Harvest Rules\n\nHarvest Timing\nTomatoes must be harvested when 80 percent of the fruit surface is red. Harvest crates may hold at most 12 kilograms. "
        "Harvested fruit must be cooled to 12 degrees within 2 hours.\n\nStorage\nStored tomatoes must be sold within 7 days. Damaged fruit must be separated before crating. "
        "Cold rooms must be cleaned every 14 days.\n")
    res = run_factory("A helper that answers greenhouse questions for volunteer gardeners.", docs, tmp_path / "out", use_llm=False)
    assert res.status == "ok"
    assert res.definition["tools"] == []
    ev = json.loads((tmp_path / "out" / "eval_set.json").read_text())
    assert len(ev) >= 20
    assert len(res.iteration_log) <= 3


def test_blocked_when_brief_and_docs_mismatch(tmp_path):
    from forgeai.cli import DEMOS
    res = run_factory("I need an assistant that answers HR policy questions for shore staff.",
                      ROOT / "demos/maritime_procurement/docs", tmp_path / "o", use_llm=False)
    assert res.status == "blocked" and (tmp_path / "o" / "BLOCKED.md").exists()
    assert "HR policy" in res.groundability["unsupported"]
    forced = run_factory("I need an assistant that answers HR policy questions for shore staff.",
                         ROOT / "demos/maritime_procurement/docs", tmp_path / "o2", use_llm=False, force=True)
    assert forced.status == "ok"


def test_fact_poor_prose_still_yields_all_eval_categories(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    (d / "onboarding.md").write_text(
        "# Onboarding Guide\n\n## First Week\nNew engineers receive a laptop from the IT desk and must complete the security awareness course before touching production systems. "
        "Your buddy will introduce you to the team and walk you through the deployment pipeline.\n\n## Code Review\nEvery change needs a review from a teammate who did not write it. "
        "Reviewers should check tests, naming and security implications. Authors must respond to comments before merging.\n\n## Incident Response\nThe on-call engineer acknowledges the page and opens an incident channel. "
        "A written post-mortem is blameless and focuses on systemic causes rather than individuals.\n")
    (d / "tools.txt").write_text(
        "Engineering Tools\n\nSource Control\nAll repositories live on the internal Git server. Branches are protected and require passing continuous integration checks before merge.\n\n"
        "Observability\nDashboards show latency and error budgets for every service. Alerts route to the on-call engineer through the paging system. Security alerts also page the on-call engineer.\n")
    res = run_factory("A buddy bot that helps new software engineers understand onboarding, code review and incident response.", d, tmp_path / "o", use_llm=False)
    assert res.status == "ok" and res.eval_meta["n_cases"] >= 20
    assert all(res.eval_meta["by_category"][c] >= 1 for c in ("grounded", "paraphrase", "ambiguous", "multi_doc", "out_of_scope"))


def test_tool_served_capabilities_are_not_demanded_from_documents(tmp_path):
    res = run_factory("Assistant for port agents that reports the current weather in port cities and says how many days remain until a deadline, and answers HR policy questions.",
                      ROOT / "demos/hr_policy/docs", tmp_path / "o", use_llm=False)
    assert res.status == "ok"
    assert {t["name"] for t in res.definition["tools"]} == {"current_date", "weather"}
    assert res.groundability["unsupported"] == []
