"""Hybrid judge. Deterministic checks decide everything that can be decided exactly
(numbers, units, citations, refusals). A local LLM is used ONLY for semantic coverage of
non-numeric ("term") facts, and ONLY when an LLM is actually available - otherwise lexical
stem matching is used and the verdict says so (`judge_mode`).

Bias mitigations (concrete, and their limits):
  * position bias   - single-answer, per-fact binary grading (no pairwise ordering); the fact
                      checklist is shuffled with a fixed seed and judged twice (forward/reversed);
                      a fact counts as covered only if BOTH passes agree (conservative).
  * verbosity bias  - judge is told to ignore length; per-fact booleans instead of a holistic
                      score; answers are truncated to 1500 chars; deterministic numeric checks are
                      length-independent.
  * self-preference - judge model can be set different from the agent model (`--judge-model`);
                      when identical the report flags the risk. The judge never sees the agent's
                      system prompt, and ground truth comes from source documents.
Limits: a 3B judge is weak; lexical fallback cannot recognise paraphrased facts; no human
calibration set exists, so judge agreement with humans is unmeasured."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from pydantic import BaseModel

from .llm import OllamaLLM, load_prompt
from .runner import AgentResponse
from .schemas import EvalCase
from .textutil import CURRENCY_UNITS, content_stems, numeric_facts, stem


@dataclass
class Verdict:
    passed: bool
    fact_score: float = 0.0
    numeric_ok: bool | None = None
    term_ok: bool | None = None
    sources_ok: bool | None = None
    citation_valid: bool | None = None
    numbers_grounded: bool | None = None
    refusal_correct: bool | None = None
    judge_mode: str = "deterministic"
    notes: list[str] = field(default_factory=list)
    missing_facts: list[str] = field(default_factory=list)
    missing_sources: list[str] = field(default_factory=list)


@dataclass
class CaseResult:
    case: EvalCase
    response: AgentResponse
    verdict: Verdict


class _Verdicts(BaseModel):
    verdicts: list[bool]


def _num_match(fact: dict, ans_facts: list[dict], ans_stems: set[str]) -> bool:
    for f in ans_facts:
        if f["num"] != fact["num"]:
            continue
        u = fact.get("unit")
        if u is None or u in CURRENCY_UNITS or u == "time" or f["unit"] == u or u in ans_stems:
            return True
    return False


class HybridJudge:
    def __init__(self, llm: OllamaLLM | None = None, agent_model: str | None = None, seed: int = 13):
        self.llm = llm
        self.agent_model = agent_model
        self.rng = random.Random(seed)
        self.llm_calls = 0

    def describe(self) -> dict:
        if self.llm is None:
            return {"mode": "deterministic_only",
                    "semantic_judge": "NOT ACTIVE (no local LLM): non-numeric facts use lexical stem matching",
                    "self_preference_risk": "n/a"}
        same = self.agent_model == self.llm.model
        return {"mode": "hybrid", "semantic_judge": f"ACTIVE ({self.llm.model}), per-fact binary, order-swapped x2",
                "self_preference_risk": "HIGH: judge model == agent model" if same else "reduced: judge model differs from agent model",
                "llm_calls": self.llm_calls}

    # ---------------------------------------------------------------- semantic
    def _semantic(self, answer: str, facts: list[str]) -> list[bool]:
        order = list(range(len(facts)))
        self.rng.shuffle(order)
        base = load_prompt("judge_semantic").split("USER:")
        sysmsg = base[0].replace("SYSTEM:", "").strip()
        res = []
        for ordering in (order, order[::-1]):
            user = base[1].replace("{facts}", str([facts[i] for i in ordering])).replace("{answer}", answer[:1500])
            out = self.llm.chat_json(sysmsg, user, _Verdicts, retries=1)
            self.llm_calls += 1
            if len(out.verdicts) != len(ordering):
                return [False] * len(facts)
            m = [False] * len(facts)
            for pos, i in enumerate(ordering):
                m[i] = out.verdicts[pos]
            res.append(m)
        return [a and b for a, b in zip(*res)]

    # ------------------------------------------------------------------ judge
    def judge(self, case: EvalCase, resp: AgentResponse) -> Verdict:
        if case.should_refuse:
            ok = resp.refused
            v = Verdict(passed=ok, refusal_correct=ok, fact_score=1.0 if ok else 0.0)
            if not ok:
                v.notes.append("answered a question that must be refused")
            return v
        v = Verdict(passed=False, refusal_correct=not resp.refused)
        if resp.refused:
            v.notes.append(f"refused an answerable question (reason: {resp.refusal_reason})")
            v.missing_facts = [f["text"] for f in case.expected_facts]
            v.missing_sources = list(case.expected_sources)
            return v
        ans = resp.answer
        ans_facts = numeric_facts(ans)
        ans_stems = set(content_stems(ans, drop=set()))
        num = [f for f in case.expected_facts if f["type"] == "numeric"]
        term = [f for f in case.expected_facts if f["type"] == "term"]
        num_hit = [f for f in num if _num_match(f, ans_facts, ans_stems)]
        v.numeric_ok = len(num_hit) == len(num)
        v.missing_facts = [f["text"] for f in num if f not in num_hit]
        term_hit = [f for f in term if f["stem"] in ans_stems]
        miss_terms = [f for f in term if f not in term_hit]
        if miss_terms and self.llm is not None:
            try:
                sem = self._semantic(ans, [f["text"] for f in miss_terms])
                term_hit += [f for f, ok in zip(miss_terms, sem) if ok]
                miss_terms = [f for f, ok in zip(miss_terms, sem) if not ok]
                v.judge_mode = "hybrid(llm semantic for non-numeric facts)"
            except Exception as exc:
                v.notes.append(f"LLM judge failed ({type(exc).__name__}); lexical fallback kept")
        v.term_ok = (len(term_hit) / len(term) >= 0.5) if term else None
        v.missing_facts += [f["text"] for f in miss_terms]
        tot = len(case.expected_facts) or 1
        v.fact_score = round((len(num_hit) + len(term_hit)) / tot, 3)
        cited = {c["source"] for c in resp.citations}
        retrieved_docs = {h["doc"] for h in resp.retrieved}
        v.citation_valid = all(s in retrieved_docs or s.startswith("tool:") for s in cited) and bool(cited)
        v.missing_sources = [s for s in case.expected_sources if s not in cited]
        v.sources_ok = not v.missing_sources
        ctx_nums = set()
        for h in resp.retrieved:
            ctx_nums |= {f["num"] for f in numeric_facts(h["text"])}
        tool_text = " ".join(c["quote"] for c in resp.citations if c["source"].startswith("tool:"))
        ctx_nums |= {f["num"] for f in numeric_facts(tool_text)}
        ans_nums = {f["num"] for f in ans_facts}
        ungrounded = ans_nums - ctx_nums
        v.numbers_grounded = not ungrounded
        if ungrounded:
            v.notes.append(f"numbers in answer absent from retrieved context: {sorted(ungrounded)}")
        v.passed = bool(v.numeric_ok and (v.term_ok in (True, None)) and v.sources_ok and v.citation_valid and v.numbers_grounded)
        if not v.passed:
            if v.missing_facts:
                v.notes.append(f"missing expected facts: {v.missing_facts}")
            if v.missing_sources:
                v.notes.append(f"expected source(s) not cited: {v.missing_sources}")
        return v


def scorecard(results: list[CaseResult]) -> dict:
    def rate(rs):
        n = len(rs)
        p = sum(1 for r in rs if r.verdict.passed)
        return {"passed": p, "total": n, "pass_rate": round(p / n, 4) if n else None}

    ans = [r for r in results if not r.case.should_refuse]
    oos = [r for r in results if r.case.should_refuse]
    return {
        "overall": rate(results),
        "dev": rate([r for r in results if r.case.split == "dev"]),
        "heldout": rate([r for r in results if r.case.split == "heldout"]),
        "by_category": {c: rate([r for r in results if r.case.category == c])
                        for c in ("grounded", "paraphrase", "ambiguous", "multi_doc", "out_of_scope")
                        if any(r.case.category == c for r in results)},
        "metrics": {
            "factual_accuracy_mean_fact_score": round(sum(r.verdict.fact_score for r in ans) / len(ans), 4) if ans else None,
            "grounding_rate": round(sum(1 for r in ans if r.verdict.sources_ok and r.verdict.citation_valid and r.verdict.numbers_grounded) / len(ans), 4) if ans else None,
            "correct_refusal_rate": round(sum(1 for r in oos if r.response.refused) / len(oos), 4) if oos else None,
            "false_refusal_rate": round(sum(1 for r in ans if r.response.refused) / len(ans), 4) if ans else None,
        },
    }


def run_eval(agent, cases: list[EvalCase], judge: HybridJudge) -> list[CaseResult]:
    out = []
    for c in cases:
        resp = agent.ask(c.question)
        out.append(CaseResult(c, resp, judge.judge(c, resp)))
    return out
