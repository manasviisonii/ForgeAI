"""End-to-end orchestration: ingest -> interview -> groundability -> generate -> eval-gen ->
baseline eval -> <=3 repair iterations -> package, smoke-test, report."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import platform
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import __version__
from .documents import chunk_documents, load_folder
from .evaluation import EvalGenerator
from .generator import build_agent_definition, derive_chunking
from .groundability import analyze
from .interviewer import cli_ask, run_interview
from .judge import HybridJudge, scorecard
from .llm import get_llm
from .optimizer import classify_all, optimise
from .reporting import build_report
from .retrieval import Retriever
from .runner import Agent


class GroundabilityBlocked(RuntimeError):
    pass


@dataclass
class FactoryResult:
    status: str                      # "ok" | "blocked"
    out_dir: Path
    requirements: dict
    groundability: dict
    definition: dict | None = None
    scorecards: list = field(default_factory=list)
    final_scorecard: dict | None = None
    iteration_log: list = field(default_factory=list)
    eval_meta: dict | None = None
    warnings: list = field(default_factory=list)
    report_path: Path | None = None
    package_dir: Path | None = None
    zip_path: Path | None = None
    modes: dict = field(default_factory=dict)


def _write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def _res_json(results):
    out = []
    for r in results:
        out.append({
            "id": r.case.id, "category": r.case.category, "split": r.case.split, "question": r.case.question,
            "should_refuse": r.case.should_refuse, "passed": r.verdict.passed,
            "refused": r.response.refused, "refusal_reason": r.response.refusal_reason,
            "answer": r.response.answer, "cited": sorted({c["source"] for c in r.response.citations}),
            "citations": r.response.citations, "coverage": r.response.coverage, "top_score": r.response.top_score,
            "retrieved_ids": [h["id"] for h in r.response.retrieved], "tool_trace": r.response.tool_trace,
            "composition_mode": r.response.mode, "verdict": r.verdict.__dict__,
            "expected_facts": r.case.expected_facts, "expected_sources": r.case.expected_sources,
        })
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_factory(brief: str, docs_dir: str | Path, out_dir: str | Path, *, unattended: bool = True,
                answers: dict | None = None, ask: Callable | None = None, model: str | None = None,
                use_llm: bool = True, judge_model: str | None = None, max_iters: int = 3, force: bool = False,
                on_stage: Callable[[str, str, dict], None] | None = None, http_get=None, seed: int = 7,
                n_cases: int = 28, command: str | None = None) -> FactoryResult:
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    stage = on_stage or (lambda name, status, info: None)

    # ---------------------------------------------------------------- ingest
    stage("ingest", "running", {})
    docs, warns = load_folder(docs_dir)
    if not docs:
        raise ValueError(f"No usable documents in {docs_dir}: {warns}")
    llm, llm_msg = get_llm(model, use_llm)
    jllm, jmsg = (get_llm(judge_model, True) if (use_llm and judge_model) else (llm, llm_msg))
    modes = {"LLM status": llm_msg}
    default_chunk = derive_chunking(docs)
    ch0 = chunk_documents(docs, default_chunk.size_words, default_chunk.overlap_words)
    retr0 = Retriever(ch0, extra_texts=[d.title for d in docs] + [h for d in docs for h in d.headings])
    stage("ingest", "done", {"documents": len(docs), "chunks": len(ch0), "warnings": warns})

    # ------------------------------------------------------------- interview
    stage("interview", "running", {})
    req = run_interview(brief, docs, ask=ask if ask else (None if unattended else cli_ask), unattended=unattended,
                        llm=llm, answers=answers)
    modes["Intake interview"] = f"{len(req.interview)} question(s) asked (max 5); requirements drafted by {req.drafted_by}"
    stage("interview", "done", {"questions": len(req.interview)})

    # ---------------------------------------------------------- groundability
    stage("groundability", "running", {})
    g = analyze(brief, retr0, llm, extra_topics=[t.strip() for turn in req.interview if turn.source == 'user' and turn.key in ('must_answer', 'scope')
                                            for t in turn.answer.split(',') if t.strip()][:6])  # only requester-supplied topics, never doc-derived headings
    req.groundability = g
    req.unsupported_topics = list(g.unsupported)      # only topics with NO evidence become must-refuse
    req.limitations.append(g.limitation_statement)    # thin-evidence (partial) topics are disclosed, not forbidden
    for t in req.unsupported_topics:
        if t not in req.must_refuse:
            req.must_refuse.append(f"{t} (not supported by the documents)")
    modes["Groundability"] = g.method
    _write(out / "requirements.json", json.loads(req.model_dump_json()))
    _write(out / "groundability_report.json", json.loads(g.model_dump_json()))
    stage("groundability", "done", {"verdict": g.verdict, "unsupported": g.unsupported, "partial": g.partial})
    if g.verdict == "blocked" and not force:
        res = FactoryResult("blocked", out, json.loads(req.model_dump_json()), json.loads(g.model_dump_json()), warnings=warns, modes=modes)
        (out / "BLOCKED.md").write_text(
            "# Agent generation blocked by the groundability guard\n\n" + g.limitation_statement +
            "\n\nThe provided documents do not support enough of the brief to build an agent that would not hallucinate the gap. "
            "Add supporting documents or revise the brief (use --force to override at your own risk).\n", encoding="utf-8")
        stage("generate", "blocked", {})
        return res

    # --------------------------------------------------------------- generate
    stage("generate", "running", {})
    definition, decision = build_agent_definition(req, docs, llm)
    pkg = out / "agent_package"
    kn = pkg / "knowledge"
    for p in Path(docs_dir).rglob("*"):
        if p.is_file() and p.suffix.lower() in {".pdf", ".md", ".txt", ".csv"} and not p.name.startswith("."):
            dest = kn / p.relative_to(docs_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
    _write(pkg / "agent.json", json.loads(definition.model_dump_json()))
    _write(out / "agent_definitions" / "agent_iter0_baseline.json", json.loads(definition.model_dump_json()))
    agent = Agent.from_package(pkg, llm=llm, http_get=http_get)
    modes["Agent generation"] = definition.generation_mode + (
        " (system prompt drafted by the local model; safety clauses appended by code)" if llm else
        " (template-rendered system prompt; NO local LLM was used to draft it)")
    modes["Answer composition"] = (f"local LLM {llm.model} with extractive fallback" if llm else "extractive multi-document composer (no LLM)")
    stage("generate", "done", {"tools": definition.tool_names, "excluded": [e["name"] for e in definition.tool_selection_excluded]})

    # -------------------------------------------------------------- eval gen
    stage("eval_generation", "running", {})
    gen = EvalGenerator(agent.docs, agent.chunks, agent.retriever, req, llm, seed=seed)
    cases, meta = gen.generate(n_target=n_cases)
    _write(out / "eval_set.json", [json.loads(c.model_dump_json()) for c in cases])
    _write(out / "eval_generation_meta.json", meta)
    modes["Eval generation"] = ("questions phrased by " + (f"local LLM {llm.model}" if llm else "deterministic templates (no LLM)")
                                + "; expected facts always extracted from source text by code")
    stage("eval_generation", "done", meta)
    judge = HybridJudge(jllm, agent_model=llm.model if llm else None)
    jd = judge.describe()
    modes["Judge"] = f"{jd['mode']} - {jd['semantic_judge']}; self-preference: {jd['self_preference_risk']}"

    # ----------------------------------------------------------- optimisation
    stage("baseline_eval", "running", {})
    def on_iter(rec):
        stage(f"iteration_{rec['iteration']}", "done", {"decision": rec.get("decision"), "changes": len(rec.get("changes", []))})
    final_def, log, runs, defs, final_run = optimise(agent, cases, judge, max_iters=max_iters, on_iter=on_iter)
    stage("baseline_eval", "done", scorecard(runs[0]))

    # -------------------------------------------------------------- artefacts
    scs = [scorecard(r) for r in runs]
    rows = [("0 (baseline)", scs[0], "-")]
    for rec in log:
        if "score_after" in rec:
            rows.append((f"{rec['iteration']}{' (reverted)' if rec['decision']=='reverted' else ''}", rec["score_after"], rec["decision"]))
    for i, (r, dfn) in enumerate(zip(runs, defs)):
        rec = next((x for x in log if x["iteration"] == i), None) if i else None
        tag = "baseline" if i == 0 else (f"iter_{i}" + ("_REVERTED" if rec and rec["decision"] == "reverted" else ""))
        d = out / "iterations" / f"{i}_{tag}"
        _write(d / "results.json", _res_json(r))
        _write(d / "scorecard.json", scs[i])
        _write(out / "agent_definitions" / f"agent_iter{i}_{tag}.json", json.loads(dfn.model_dump_json()))
        if rec:
            _write(d / "changes.json", {"changes": rec["changes"], "decision": rec["decision"], "stop_reason": rec.get("stop_reason"),
                                         "score_before": rec["score_before"], "score_after": rec.get("score_after")})
    _write(out / "iteration_log.json", log)
    final_def_json = json.loads(final_def.model_dump_json())
    _write(pkg / "agent.json", final_def_json)
    fsc = scorecard(final_run)
    _write(out / "final_scorecard.json", fsc)
    fails = classify_all(final_run, agent)
    by_id = {r.case.id: r for r in final_run}
    remaining = [{**f, "category_of_case": by_id[f["case_id"]].case.category, "question": by_id[f["case_id"]].case.question,
                  "answer": by_id[f["case_id"]].response.answer} for f in fails]
    _write(out / "failures_final.json", remaining)

    # smoke test: load the written artifact from disk and use it
    fresh = Agent.from_package(pkg, llm=llm, http_get=http_get)
    g_case = next(c for c in cases if not c.should_refuse)
    o_case = next((c for c in cases if c.should_refuse), None)
    smoke = {"loaded_from": str(pkg / "agent.json"), "grounded_question": g_case.question,
             "grounded_response": fresh.ask(g_case.question).to_dict() if g_case else None}
    smoke["grounded_has_citation"] = bool(smoke["grounded_response"]["citations"]) and not smoke["grounded_response"]["refused"]
    if o_case:
        r_o = fresh.ask(o_case.question)
        smoke["out_of_scope_question"] = o_case.question
        smoke["out_of_scope_refused"] = r_o.refused
    for r in (smoke["grounded_response"],):
        r["retrieved"] = [{k: v for k, v in h.items() if k != "text"} for h in r["retrieved"]]
    _write(out / "smoke_test.json", smoke)

    limitations = [
        "The eval set is synthetic and derived from the same documents the agent uses; pass rates are optimistic and say nothing certain about real user questions.",
        "Question-quality filtering drops questions whose gold sentence is not the unique best sentence, biasing the set toward lexically resolvable questions.",
        ("Offline deterministic fallback was used: no local LLM drafted the prompt, phrased questions, composed answers or judged semantics."
         if not llm else f"Local model {llm.model} was used for drafting/phrasing/composition; small models can still produce weak questions, prompts and judgements."),
        "Judge: " + (jd["semantic_judge"]) + ". Judge agreement with humans was never measured (no human-labelled calibration set).",
        "Retrieval is lexical (TF-IDF word + char) unless sentence-transformers is installed; paraphrases with no shared vocabulary can be missed.",
        "The critic tunes parameters (top_k, thresholds, composition budget) and appends prompt clauses; it does not rewrite chunking, retrieval algorithms or documents.",
        "Held-out split is only 1/3 of a small set (n~9): differences of one case are noise.",
        "The extractive composer concatenates the best sentence(s) and, with source_diversity on, a second-document sentence that can be only tangentially related; the LLM composer (if available) is meant to fix this but was not benchmarked here.",
        "No OCR; no table understanding beyond CSV rows; no multi-turn memory in the generated agent.",
    ] + [x for x in final_def.limitations if x.startswith("The provided documents")]
    ctx = {"run_name": out.name, "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "version": __version__,
           "modes": modes, "requirements": json.loads(req.model_dump_json()), "groundability": json.loads(g.model_dump_json()),
           "definition": final_def_json, "eval_meta": meta, "scorecards": scs, "final_scorecard": fsc, "scorecard_rows": rows,
           "iteration_log": log, "remaining_failures": remaining, "final_results": _res_json(final_run), "limitations": limitations,
           "command": command or f'python -m forgeai build --brief "{brief}" --docs {docs_dir} --out {out}'}
    (out / "REPORT.md").write_text(build_report(ctx), encoding="utf-8")
    passport = {
        "forgeai_version": __version__, "python": sys.version.split()[0], "platform": platform.platform(),
        "timestamp_utc": ctx["timestamp"], "modes": modes, "model": llm.model if llm else None, "judge_model": jllm.model if jllm else None,
        "documents": [{"file": d.name, "sha256": d.sha256, "words": d.n_words} for d in docs],
        "eval_set_sha256": _sha(out / "eval_set.json"), "final_agent_sha256": _sha(pkg / "agent.json"),
        "seed": seed, "iterations_run": len(log), "max_iterations": 3, "loader_warnings": warns,
        "llm_calls_generation_and_eval": llm.calls if llm else 0, "judge": jd,
        "command": ctx["command"],
    }
    _write(out / "evidence_passport.json", passport)
    zip_path = Path(shutil.make_archive(str(out / "agent_package"), "zip", pkg))
    stage("package", "done", {"zip": str(zip_path)})
    return FactoryResult("ok", out, ctx["requirements"], ctx["groundability"], final_def_json, scs, fsc, log, meta, warns,
                         out / "REPORT.md", pkg, zip_path, modes)
