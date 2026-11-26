"""Critic-optimizer. Every failed case is classified into exactly one of:
retrieval_miss | prompt_defect | hallucination | wrong_refusal
using evidence (was the gold passage retrieved? what did the abstention gate say? did the
answer contain ungrounded numbers?). Fixes are targeted parameter/prompt-clause edits, never a
regeneration. The loop re-runs the SAME eval set, accepts a change set only if the dev-split
score improves, reverts otherwise, and stops after 3 iterations or on stagnation. Only the dev
split is inspected by the critic; the held-out split is reported but never used to choose fixes."""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

from .judge import CaseResult, HybridJudge, run_eval, scorecard
from .runner import Agent
from .schemas import AgentDefinition, EvalCase

CATEGORIES = ("retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal")
TOPK_CAP = 10
CLAUSES = {
    "hallucination": "Before answering, verify that every number, name and date in your answer appears verbatim in CONTEXT; if not, refuse.",
    "prompt_defect": "Address every part of the question; when it concerns several topics or documents, answer each part and cite each source.",
    "wrong_refusal": "If CONTEXT contains a partial answer, give it with citations instead of refusing.",
}


def _n(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _gold_present(case: EvalCase, texts: list[str]) -> bool:
    refs = case.provenance.get("source_refs", [])
    return bool(refs) and all(any(_n(r["sentence"]) in _n(t) for t in texts) for r in refs)


def _gold_rank(case: EvalCase, agent: Agent, depth: int = 50) -> int | None:
    refs = case.provenance.get("source_refs", [])
    worst = 0
    for r in refs:
        found = None
        for i, (c, _) in enumerate(agent.retriever.search(case.question, depth), start=1):
            if _n(r["sentence"]) in _n(c.text):
                found = i
                break
        if found is None:
            return None
        worst = max(worst, found)
    return worst or None


def classify(res: CaseResult, agent: Agent) -> tuple[str, str]:
    c, r, v = res.case, res.response, res.verdict
    if c.should_refuse:
        return "hallucination", (f"answered an out-of-scope question (coverage={r.coverage}, top_score={r.top_score}); "
                                 f"the abstention gate let it through")
    texts = [h["text"] for h in r.retrieved]
    present = _gold_present(c, texts)
    if r.refused:
        if present:
            return "wrong_refusal", (f"gold passage was retrieved but gate '{r.refusal_reason}' refused "
                                     f"(coverage={r.coverage}, top_score={r.top_score})")
        rank = _gold_rank(c, agent)
        return "retrieval_miss", (f"gold passage not in top-{agent.d.retrieval.top_k}; first rank in top-50: {rank}; "
                                  f"refusal reason '{r.refusal_reason}'")
    if not present:
        rank = _gold_rank(c, agent)
        return "retrieval_miss", f"gold passage(s) not among the {len(r.retrieved)} retrieved chunks (gold rank: {rank})"
    if v.numbers_grounded is False or v.citation_valid is False:
        return "hallucination", "; ".join(v.notes) or "answer not supported by retrieved context"
    return "prompt_defect", ("gold passage was retrieved but the composed answer lacks " +
                             ", ".join(filter(None, [f"facts {v.missing_facts}" if v.missing_facts else "",
                                                     f"citations for {v.missing_sources}" if v.missing_sources else ""])) or "required content")


@dataclass
class Change:
    field: str
    before: object
    after: object
    category: str
    rationale: str
    targets: list[str]
    effective_in_deterministic_mode: bool = True


def _calibrate_coverage(results: list[CaseResult], current: float) -> float | None:
    """Pick the coverage threshold that best separates should-answer from should-refuse cases on
    the DEV split (maximise correct gate decisions; ties -> widest margin)."""
    pts = [(r.response.coverage, r.case.should_refuse) for r in results if r.case.split == "dev"
           and (r.case.should_refuse or r.response.retrieved)]
    vals = sorted({round(c, 3) for c, _ in pts})
    if len(vals) < 2:
        return None
    cands = [(a + b) / 2 for a, b in zip(vals, vals[1:])] + [current]

    def acc(t):
        return sum(1 for c, refuse in pts if (c < t) == refuse)

    best = max(cands, key=lambda t: (acc(t), -abs(t - current)))
    return round(best, 3) if acc(best) > acc(current) else None


def propose(defn: AgentDefinition, results: list[CaseResult], agent: Agent) -> tuple[AgentDefinition, list[Change], dict]:
    new = copy.deepcopy(defn)
    cfg = new.retrieval
    dev_fail = [r for r in results if r.case.split == "dev" and not r.verdict.passed]
    cls = {r.case.id: classify(r, agent) for r in dev_fail}
    by_cat: dict[str, list[CaseResult]] = {k: [] for k in CATEGORIES}
    for r in dev_fail:
        by_cat[cls[r.case.id][0]].append(r)
    changes: list[Change] = []

    # retrieval_miss -> raise top_k just enough for the feasible failures
    rm = by_cat["retrieval_miss"]
    if rm:
        ranks = [(r.case.id, _gold_rank(r.case, agent)) for r in rm]
        feas = [(i, k) for i, k in ranks if k is not None and k <= TOPK_CAP]
        if feas and cfg.top_k < TOPK_CAP:
            need = min(max(k for _, k in feas), TOPK_CAP)
            new_k = max(need, cfg.top_k + 1)
            changes.append(Change("retrieval.top_k", cfg.top_k, new_k, "retrieval_miss",
                                  f"gold passages appear at ranks {sorted(k for _, k in feas)} but only top-{cfg.top_k} are retrieved",
                                  [i for i, _ in feas]))
            cfg.top_k = new_k
    # abstention calibration covers wrong_refusal (coverage gate) + hallucination (answered OOS)
    gate_fail = [r for r in by_cat["wrong_refusal"] if r.response.refusal_reason == "coverage"] + \
                [r for r in by_cat["hallucination"] if r.case.should_refuse]
    if gate_fail:
        t = _calibrate_coverage(results, cfg.coverage_threshold)
        if t is not None:
            changes.append(Change("retrieval.coverage_threshold", cfg.coverage_threshold, t,
                                  "wrong_refusal" if t < cfg.coverage_threshold else "hallucination",
                                  "threshold re-fit on the dev split to best separate answerable from out-of-scope coverage values",
                                  [r.case.id for r in gate_fail]))
            cfg.coverage_threshold = t
    sg = [r for r in by_cat["wrong_refusal"] if r.response.refusal_reason == "score"]
    if sg:
        new_s = round(max(0.02, 0.8 * min(r.response.top_score for r in sg)), 3)
        if new_s < cfg.score_threshold:
            changes.append(Change("retrieval.score_threshold", cfg.score_threshold, new_s, "wrong_refusal",
                                  "best chunk score of wrongly refused cases fell below the abstention score gate",
                                  [r.case.id for r in sg]))
            cfg.score_threshold = new_s
    # prompt_defect -> composition parameters
    pd = by_cat["prompt_defect"]
    if pd:
        multi_missing = [r for r in pd if r.verdict.missing_sources and len(r.case.expected_sources) > 1]
        if multi_missing and not cfg.source_diversity:
            changes.append(Change("retrieval.source_diversity", False, True, "prompt_defect",
                                  "multi-document questions were answered from a single document; compose from >=2 sources",
                                  [r.case.id for r in multi_missing]))
            cfg.source_diversity = True
        elif cfg.answer_sentences < 4:
            changes.append(Change("retrieval.answer_sentences", cfg.answer_sentences, cfg.answer_sentences + 1,
                                  "prompt_defect", "answers omitted expected facts that were present in retrieved context",
                                  [r.case.id for r in pd]))
            cfg.answer_sentences += 1
    # prompt clauses (effective only when a local LLM composes answers)
    for cat in ("hallucination", "prompt_defect", "wrong_refusal"):
        if by_cat[cat] and CLAUSES[cat] not in new.system_prompt:
            before = new.system_prompt
            new.system_prompt += f"\n{len(new.prompt_clauses_added) + 7}. {CLAUSES[cat]}"
            new.prompt_clauses_added.append(CLAUSES[cat])
            changes.append(Change("system_prompt", "(prompt without this clause)", f"+clause: {CLAUSES[cat]}", cat,
                                  "targeted prompt clause for this failure category",
                                  [r.case.id for r in by_cat[cat]], effective_in_deterministic_mode=False))
    return new, changes, {k: [(r.case.id, cls[r.case.id][1]) for r in v] for k, v in by_cat.items()}


def classify_all(results: list[CaseResult], agent: Agent) -> list[dict]:
    out = []
    for r in results:
        if r.verdict.passed:
            continue
        cat, why = classify(r, agent)
        out.append({"case_id": r.case.id, "category": cat, "split": r.case.split, "reason": why})
    return out


def optimise(agent: Agent, cases: list[EvalCase], judge: HybridJudge, max_iters: int = 3, on_iter=None):
    """Returns (final_definition, iteration_records, all_runs). runs[0] is the baseline."""
    assert max_iters <= 3
    runs = [run_eval(agent, cases, judge)]
    final_run = runs[0]
    defs = [copy.deepcopy(agent.d)]
    log: list[dict] = []
    current_def = agent.d
    for it in range(1, max_iters + 1):
        cur = runs[-1]
        sc = scorecard(cur)
        dev_fail = [r for r in cur if r.case.split == "dev" and not r.verdict.passed]
        rec = {"iteration": it, "score_before": sc, "failures_before": classify_all(cur, agent)}
        if not dev_fail:
            rec.update(decision="none", stop_reason="no failures on the dev split; nothing to repair", changes=[])
            log.append(rec)
            break
        new_def, changes, detail = propose(current_def, cur, agent)
        rec["failure_detail_dev"] = detail
        rec["changes"] = [c.__dict__ for c in changes]
        if not changes:
            rec.update(decision="none", stop_reason="critic found no applicable fix for the remaining failures")
            log.append(rec)
            break
        agent.set_definition(new_def)
        new_run = run_eval(agent, cases, judge)
        nsc = scorecard(new_run)
        rec["score_after"] = nsc
        before_ids = {r.case.id for r in cur if not r.verdict.passed}
        after_ids = {r.case.id for r in new_run if not r.verdict.passed}
        rec["fixed_cases"] = sorted(before_ids - after_ids)
        rec["newly_broken_cases"] = sorted(after_ids - before_ids)
        for ch in rec["changes"]:
            if not ch.get("effective_in_deterministic_mode", True) and agent.llm is None:
                ch["targets_resolved"] = None      # a prompt clause cannot affect the deterministic composer: no credit claimed
            else:
                ch["targets_resolved"] = [t for t in ch["targets"] if t not in after_ids]
        if nsc["dev"]["passed"] > sc["dev"]["passed"]:
            rec["decision"] = "accepted"
            runs.append(new_run)
            final_run = new_run
            defs.append(copy.deepcopy(new_def))
            current_def = new_def
            if after_ids == set():
                rec["stop_reason"] = "all cases pass (suspicious on a synthetic set: see report limitations)"
                log.append(rec)
                if on_iter: on_iter(rec)
                break
        else:
            rec["decision"] = "reverted"
            rec["stop_reason"] = "dev score did not improve (stagnation or regression); changes reverted"
            agent.set_definition(current_def)
            rec["reverted_run_kept_for_audit"] = True
            runs.append(new_run)  # keep for audit; final definition stays on previous best
            defs.append(copy.deepcopy(new_def))
            log.append(rec)
            if on_iter: on_iter(rec)
            break
        log.append(rec)
        if on_iter: on_iter(rec)
    return current_def, log, runs, defs, final_run
