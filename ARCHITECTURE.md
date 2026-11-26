# ForgeAI architecture and design rationale

```
brief + folder ─► ingest ─► interview ─► groundability ─► generator ─► eval-generator ─► baseline eval
                  (documents)(≤5 Q)      (guard)         (agent.json)  (≥20 cases)       │
                                                                                          ▼
         package + report + passport ◄─ final eval ◄─ re-run SAME set ◄─ critic/optimizer (≤3 iters, revert on regress)
```

## Modules
| Module | Role | Key design decisions |
|---|---|---|
| `documents.py` | PDF (PyMuPDF blocks) / MD / TXT / CSV, nested folders | corrupt/empty/scanned files → warning, never crash; headings detected; sentence-aware chunks with overlap, never crossing pages (exact page provenance); one CSV row = one chunk |
| `retrieval.py` | TF-IDF word (stems+bigrams) 0.7 + char n-gram 0.3; optional dense blend | **IDF-weighted coverage**: fraction of the query's IDF mass found in retrieved text; OOV terms get max IDF so out-of-scope questions score ≈0 even if they share generic words |
| `tools.py` | whitelist: `csv_lookup`, `calculator`, `current_date`, `weather` | calculator = AST walker (no `eval`, exponent/length caps); weather = Open-Meteo only, host allow-list, 5 s timeout, injectable HTTP for tests; every call validated, timed, traced; non-attached tools unreachable |
| `interviewer.py` | ≤5 questions, skips what the brief already answers; `--unattended` defaults recorded as such | requirement fields: scope, audience, tone, must_answer, must_refuse |
| `groundability.py` | requested topics vs evidence | topics extracted from the brief; support = IDF-weighted term presence (synonym-aware, operation words like "total" ignored, tool-served capabilities exempt) + retrieval score; verdict ok/warn/blocked; limitation statement; unsupported topics become must-refuse |
| `generator.py` | declarative `AgentDefinition` | tools chosen **from requester-side text only** (brief + requirements), needing ≥2 distinct signals for csv/calculator — a CSV file alone never attaches `csv_lookup`; safety clauses appended by code so a weak model cannot drop them |
| `runner.py` | generic runtime | injection screen → retrieval → tool routing → abstention gate (score + coverage) → compose (LLM w/ bounded JSON retries, else extractive multi-doc) → **citation gate** (only retrieved docs/attached tools) |
| `evaluation.py` | eval generator | ground truth extracted from source text by code; question-quality filter; stratified dev/held-out split; full provenance |
| `judge.py` | hybrid judge | exact numeric/unit/citation/refusal checks; LLM only for non-numeric facts and only if present |
| `optimizer.py` | critic-optimizer | evidence-based 4-way classification; targeted fixes; accept only if dev improves, else revert; ≤3 iterations; held-out never inspected |
| `factory.py`/`reporting.py` | orchestration, artifacts, report | every stage records whether an LLM was actually used |

## Algorithms in a viva-friendly nutshell
**Abstention gate.** Refuse if best chunk score < `score_threshold` or IDF-coverage < `coverage_threshold`.
Coverage = Σidf(query terms found in top-3 chunks) / Σidf(all query terms). Unknown terms carry the highest IDF, so
"What is the capital of Australia?" has coverage 0 while "What is the hotel limit?" ≈1.

**Eval generation without circularity.** (1) sentences with numbers/modal verbs are candidates, round-robin across documents;
(2) expected facts (numbers+units, times, or rare terms) are extracted from the sentence; (3) a question is phrased by template
or LLM (LLM sees only passage + facts; leaked-answer questions are rejected); (4) *uniqueness filter* keeps a question only if
its gold sentence is the single best IDF-overlap sentence in the corpus; (5) paraphrases (generic synonym map / LLM), terse
ambiguous questions, two-document questions (relatedness by shared distinctive stems or CSV-attribute ↔ passage), and
out-of-scope questions (topics verified absent from the corpus + general pool + one injection probe). The agent's answers are never used as ground truth.
The filter in (4) biases the set toward lexically resolvable questions — disclosed in every report.

**Failure taxonomy (rule-based, evidence-based).**
| Situation | Class |
|---|---|
| out-of-scope answered | hallucination |
| answerable, refused, gold passage retrieved | wrong_refusal |
| answerable, gold passage not in top-k | retrieval_miss |
| answered with numbers/citations not supported by retrieval | hallucination |
| gold retrieved, answer lacks facts/sources | prompt_defect |

**Fixes.** retrieval_miss → raise `top_k` just enough for the ranks observed (cap 10). Gate errors → re-fit
`coverage_threshold` on the dev split to maximise correct answer/refuse decisions. prompt_defect → enable `source_diversity`
for multi-doc failures, else `answer_sentences += 1`. Prompt clauses are also appended per category but marked
"LLM-mode only"; no credit is claimed for them in deterministic mode. A change set is kept only if dev pass-count rises.

## Bias mitigation in the judge (and limits)
Position bias: per-fact binary grading, shuffled seeded checklist, judged forward and reversed, counted only if both agree.
Verbosity bias: per-fact booleans (not holistic), "ignore length" instruction, truncation, numeric checks length-independent.
Self-preference: separate `--judge-model` supported; risk flagged when equal. Limits: small judge models are noisy; no human
calibration; offline mode uses lexical stems and says so.

## Security
Documents are untrusted: injection phrases in retrieved sentences are dropped from composition; system prompt declares CONTEXT untrusted;
citation gate strips unretrieved sources; generated agents have no shell/URL tool; the only network host is Open-Meteo (allow-listed).

## Not implemented / future
Prompt tournament, token/latency budget, regression mode, hosting, OCR, multi-turn memory, human-calibrated judge, query rewriting.
