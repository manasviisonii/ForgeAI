# ForgeAI — The Agent That Builds Agents

Give ForgeAI a one-paragraph brief and a folder of documents (PDF / MD / TXT / CSV). It interviews you (≤5 questions),
checks that the documents can actually support the brief, generates a declarative agent, auto-generates an evaluation set
from the documents, judges the agent, classifies every failure, applies targeted fixes (≤3 iterations), and hands back a
runnable agent plus an honest report.

> **Honesty box (read this).** All committed demo outputs in `outputs/` were produced in **deterministic fallback mode**
> (`--no-llm`): the build sandbox had **no Ollama / local model**. The local-LLM code paths (intake drafting, system-prompt
> drafting, question phrasing, answer composition, semantic judge) are implemented and protocol-tested against a fake Ollama
> server (`tests/test_llm_paths.py`), but they have **not been run against a real model here**. Run
> `python -m forgeai demo all` on a machine with Ollama to get the full open-model demo. Every report states which mode ran.

## Quick start (macOS)

```bash
cd forgeai_project
./scripts/setup_mac.sh            # venv + deps + doctor     (or: python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[ui,dev]")
source .venv/bin/activate
pytest -q                         # 43 tests, offline, ~3 s
python -m forgeai demo all --no-llm            # both demos, offline, deterministic
python -m forgeai chat --agent outputs/hr_policy/agent_package --no-llm
streamlit run app.py              # ForgeAI Control Room
```

Full open-model mode (optional):
```bash
brew install ollama && (ollama serve &) && ollama pull qwen2.5:3b
python -m forgeai doctor          # should say: Ollama model 'qwen2.5:3b' available
python -m forgeai demo all        # same commands, no flag => uses the local model when reachable
```
Optional dense retrieval: `pip install sentence-transformers` (blended with TF-IDF; untested in the offline sandbox).

## The live-review command (unseen brief + folder)

```bash
./scripts/run_hidden.sh "One-paragraph brief here" /path/to/unseen/folder          # add --no-llm for the offline smoke test
# equivalent: python -m forgeai hidden --brief "..." --docs /path --unattended
```
Output lands in `outputs/hidden_<timestamp>/` (requirements, definitions, eval set, per-iteration results, REPORT.md,
`agent_package/` + zip). It finishes by printing the chat command. If the groundability guard returns **blocked**, nothing is
generated (see `BLOCKED.md`); add `--force` to override.

## What is in the box

| Path | Purpose |
|---|---|
| `forgeai/` | the factory + runtime (see ARCHITECTURE.md) |
| `prompts/` | every generation / judging prompt template (provenance hash recorded on each eval case) |
| `demos/…/docs/` | committed demo documents (fictional; synthesis prompts in `prompts/demo_doc_synthesis.md`) |
| `outputs/hr_policy/`, `outputs/maritime_procurement/` | full committed artifacts of both runs |
| `app.py` | Streamlit Control Room (interview panel, groundability, live stages, charts from real data, diffs, chat, download) |
| `tests/` | 43 tests: unit, safety, E2E, unseen-folder, LLM-protocol |

Each run folder contains: `requirements.json`, `groundability_report.json`, `agent_package/agent.json` (+ `knowledge/`),
`agent_definitions/` (one per iteration), `eval_set.json` + `eval_generation_meta.json`, `iterations/*/{results,scorecard,changes}.json`,
`iteration_log.json`, `final_scorecard.json`, `failures_final.json`, `REPORT.md`, `evidence_passport.json`, `smoke_test.json`, `agent_package.zip`.

## Committed demo results (deterministic mode, synthetic eval — optimistic, see limits)

| Demo | Docs | Tools attached | Cases | Baseline → Final | Dev / Held-out (final) | Remaining failures |
|---|---|---|---|---|---|---|
| HR policy (shore staff) | 4 (md, pdf, txt, md) | **none** | 31 | 26/31 (83.9%) → 28/31 (90.3%) | 90.5% / 90.0% | 3 (1 held-out paraphrase wrong-refusal; 2 dev multi-doc prompt defects) |
| Ship spares procurement | CSV + 3 docs | `csv_lookup`, `calculator` | 27 | 19/27 (70.4%) → 26/27 (96.3%) | 94.7% / 100% | 1 (dev multi-doc prompt defect) |

Iteration 2 was **reverted** in both demos (dev score did not improve), and the remaining failures are explained in each REPORT. This eval is generated from the same documents, filtered for lexically
resolvable questions, and (in offline mode) judged lexically. The baseline config is a deliberately generic default
(`top_k=3`, one answer sentence, no source diversity), so much of the gain is the critic discovering that multi-document
questions need source diversity (and, in procurement, a re-fit abstention gate) — a real but modest form of self-improvement. See `outputs/*/REPORT.md`.

## Known limitations (summary)
- Synthetic eval ⇒ optimistic scores; generalisation to real user questions is **unknown**.
- Offline mode has no LLM: lexical retrieval, extractive answers, lexical semantic matching. Paraphrases with no shared vocabulary can be missed.
- Judge ↔ human agreement was never measured (no labelled calibration set). Self-preference risk is flagged when judge model == agent model.
- Critic tunes parameters and appends prompt clauses; it does not rewrite chunking, retrieval or documents. Prompt clauses affect only LLM-composed answers.
- Groundability is lexical + a small generic synonym table; it can misjudge (both ways). It is a guard, not a proof.
- No OCR, no multi-turn memory, no token/latency budget enforcement, no hosting.
