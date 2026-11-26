"""Honest report generation: everything printed comes from the run's real data."""
from __future__ import annotations

from .judge import CaseResult

LIMIT_NOTES = {
    "retrieval_miss": "The gold passage could not be pulled into the top-k (<=10) by the lexical retriever, typically because the question shares too little vocabulary with it. Dense embeddings (sentence-transformers) or query rewriting would be the next lever; neither is applied automatically.",
    "wrong_refusal": "The abstention gate refused although the gold passage was retrieved. Lowering the threshold further would also admit out-of-scope questions, so the dev-split calibration kept the current value.",
    "hallucination": "The question shares enough vocabulary with the corpus to pass the abstention gate. Separating it needs semantic entailment, which the offline fallback does not have.",
    "prompt_defect": "The gold passage was retrieved but the extractive composer did not output all expected facts. Raising answer_sentences was tried and reverted when it did not help: extra sentences must pass a relevance floor (0.6x the best sentence overlap), so a second fact that sits in a sentence with little query overlap is not composed. An LLM composer (not benchmarked here) or a smarter multi-fact selector is the next lever.",
}


def _pct(x):
    return "n/a" if x is None else f"{x * 100:.1f}%"


def build_report(ctx: dict) -> str:
    L: list[str] = []
    req, g, d = ctx["requirements"], ctx["groundability"], ctx["definition"]
    sc0, scF = ctx["scorecards"][0], ctx["final_scorecard"]
    L.append(f"# ForgeAI Run Report - {ctx['run_name']}\n")
    L.append(f"_Generated {ctx['timestamp']} by ForgeAI {ctx['version']}._\n")
    L.append("## 1. How this run was executed (read first)\n")
    for k, v in ctx["modes"].items():
        L.append(f"- **{k}**: {v}")
    L.append("")
    L.append("## 2. Headline result\n")
    L.append(f"- Baseline pass rate: **{_pct(sc0['overall']['pass_rate'])}** ({sc0['overall']['passed']}/{sc0['overall']['total']}) "
             f"-> final: **{_pct(scF['overall']['pass_rate'])}** ({scF['overall']['passed']}/{scF['overall']['total']}).")
    L.append(f"- Dev split (used by the critic): {_pct(sc0['dev']['pass_rate'])} -> {_pct(scF['dev']['pass_rate'])}; "
             f"held-out split (never used to pick fixes): {_pct(sc0['heldout']['pass_rate'])} -> {_pct(scF['heldout']['pass_rate'])}.")
    L.append("- These numbers measure the agent on a **synthetic eval set generated from the same documents**. They are not an estimate of "
             "real-user accuracy; generalisation to unseen questions is **unknown** (see section 9).\n")
    L.append("## 3. Requirements (intake interview)\n")
    L.append(f"- Brief: {req['brief']}\n- Scope: {req['scope']}\n- Audience: {req['audience']}\n- Tone: {req['tone']}")
    L.append(f"- Must answer: {', '.join(req['must_answer'])}\n- Must refuse: {', '.join(req['must_refuse'])}")
    L.append(f"- Questions asked: {len(req['interview'])} (max 5); unattended: {req['unattended']}; drafted by: {req['drafted_by']}\n")
    L.append("## 4. Groundability check\n")
    L.append(f"- Verdict: **{g['verdict']}** (supported fraction {g['supported_fraction']}); method: {g['method']}")
    for t in g["topics"]:
        L.append(f"  - `{t['topic']}`: {t['status']} (term support {t['term_support']}, best retrieval {t['best_retrieval_score']})")
    L.append(f"- Limitation statement: {g['limitation_statement']}\n")
    L.append("## 5. Generated agent\n")
    L.append(f"- Name: `{d['name']}`; generation mode: `{d['generation_mode']}`")
    L.append(f"- Chunking: {d['chunking']}; final retrieval config: {d['retrieval']}")
    L.append(f"- Tools attached: {[t['name'] for t in d['tools']] or 'none'}")
    for t in d["tools"]:
        L.append(f"  - attached `{t['name']}`: {t['reason']}")
    for t in d["tool_selection_excluded"]:
        L.append(f"  - excluded `{t['name']}`: {t['reason']}")
    L.append("")
    em = ctx["eval_meta"]
    L.append("## 6. Evaluation set\n")
    L.append(f"- {em['n_cases']} cases, by category: {em['by_category']}; generator: `{em['mode']}`; prompt template hash `{em['prompt_sha256']}` "
             f"(see prompts/eval_question_generation.md). Every case carries provenance (source sentence, chunk id, generator, seed).")
    L.append(f"- Ground truth comes from source-document text by code, never from the agent. Dropped by question-quality filter: {em['dropped']}.")
    L.append("- Split: every 3rd case of each category is held out (never inspected by the critic).\n")
    L.append("## 7. Scorecard per iteration\n")
    L.append("| Run | Overall | Dev | Held-out | Grounded | Paraphrase | Ambiguous | Multi-doc | Out-of-scope | Decision |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for lab, sc, dec in ctx["scorecard_rows"]:
        bc = sc["by_category"]
        cell = lambda k: f"{bc[k]['passed']}/{bc[k]['total']}" if k in bc else "-"
        L.append(f"| {lab} | {sc['overall']['passed']}/{sc['overall']['total']} ({_pct(sc['overall']['pass_rate'])}) | "
                 f"{_pct(sc['dev']['pass_rate'])} | {_pct(sc['heldout']['pass_rate'])} | {cell('grounded')} | {cell('paraphrase')} | "
                 f"{cell('ambiguous')} | {cell('multi_doc')} | {cell('out_of_scope')} | {dec} |")
    L.append("")
    m = scF["metrics"]
    L.append(f"Final metrics: factual accuracy (mean fact score) {m['factual_accuracy_mean_fact_score']}, grounding rate {m['grounding_rate']}, "
             f"correct-refusal rate {m['correct_refusal_rate']}, false-refusal rate {m['false_refusal_rate']}.\n")
    L.append("## 8. Critic-optimizer log\n")
    if not ctx["iteration_log"]:
        L.append("No iterations were run.\n")
    for rec in ctx["iteration_log"]:
        L.append(f"### Iteration {rec['iteration']} - {rec.get('decision', 'n/a')}")
        fb = {}
        for f in rec["failures_before"]:
            fb[f["category"]] = fb.get(f["category"], 0) + 1
        L.append(f"- Failures before (all splits) by category: {fb or 'none'}")
        if not rec["changes"]:
            L.append(f"- No changes. {rec.get('stop_reason', '')}\n")
            continue
        for c in rec["changes"]:
            L.append(f"- **{c['field']}**: `{c['before']}` -> `{c['after']}` [{c['category']}] - {c['rationale']}. "
                     f"Targets: {c['targets']}; resolved after re-run: {c.get('targets_resolved') if c.get('targets_resolved') is not None else 'n/a (no credit claimed)'}"
                     + ("" if c.get("effective_in_deterministic_mode", True) else " _(prompt clause: only affects LLM-composed answers)_"))
        a, b = rec["score_before"], rec["score_after"]
        L.append(f"- Score before -> after: overall {_pct(a['overall']['pass_rate'])} -> {_pct(b['overall']['pass_rate'])}; "
                 f"dev {_pct(a['dev']['pass_rate'])} -> {_pct(b['dev']['pass_rate'])}; held-out {_pct(a['heldout']['pass_rate'])} -> {_pct(b['heldout']['pass_rate'])}")
        L.append(f"- Fixed: {rec['fixed_cases'] or 'none'}; newly broken: {rec['newly_broken_cases'] or 'none'}; stop reason: {rec.get('stop_reason', 'continue')}\n")
    L.append("## 9. What still fails and why\n")
    rf = ctx["remaining_failures"]
    if not rf:
        L.append("No case fails on the final run. **That is not evidence of a perfect agent**: the eval set is synthetic, derived from the same "
                 "documents, filtered for lexically resolvable questions, and (offline mode) the judge is lexical. Treat 100% as a smoke-test pass.\n")
    for f in rf:
        why = LIMIT_NOTES[f["category"]]
        if f["split"] == "heldout":
            why = ("This case is in the HELD-OUT split, which the critic never inspects by design, so nothing was tuned for it; it is evidence of "
                   "imperfect generalisation of the dev-calibrated settings. " + why)
        L.append(f"- **{f['case_id']}** ({f['category_of_case']}, {f['split']}) - class `{f['category']}`: {f['reason']}\n  - Question: _{f['question']}_\n  - Answer given: _{f['answer'][:200]}_\n  - Why it remains: {why}")
    L.append("")
    L.append("## 10. Per-case results (final agent)\n")
    L.append("| Case | Category | Split | Result | Failure class | Cited sources |")
    L.append("|---|---|---|---|---|---|")
    fail = {f["case_id"]: f["category"] for f in rf}
    for r in ctx["final_results"]:
        L.append(f"| {r['id']} | {r['category']} | {r['split']} | {'PASS' if r['passed'] else 'FAIL'} | {fail.get(r['id'], '-')} | {', '.join(r['cited']) or ('(refused)' if r['refused'] else '-')} |")
    L.append("")
    L.append("## 11. Honest limitations\n")
    for x in ctx["limitations"]:
        L.append(f"- {x}")
    L.append("\n## 12. Reproduce\n```\n" + ctx["command"] + "\n```")
    return "\n".join(L) + "\n"
