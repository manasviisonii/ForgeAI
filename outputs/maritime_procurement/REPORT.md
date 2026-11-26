# ForgeAI Run Report - maritime_procurement

_Generated 2026-11-25T19:27:26+00:00 by ForgeAI 1.0.0._

## 1. How this run was executed (read first)

- **LLM status**: LLM disabled by user (--no-llm): deterministic fallback in use
- **Intake interview**: 3 question(s) asked (max 5); requirements drafted by deterministic heuristics
- **Groundability**: deterministic topic extraction + IDF term-support + retrieval score
- **Agent generation**: deterministic (template-rendered system prompt; NO local LLM was used to draft it)
- **Answer composition**: extractive multi-document composer (no LLM)
- **Eval generation**: questions phrased by deterministic templates (no LLM); expected facts always extracted from source text by code
- **Judge**: deterministic_only - NOT ACTIVE (no local LLM): non-numeric facts use lexical stem matching; self-preference: n/a

## 2. Headline result

- Baseline pass rate: **70.4%** (19/27) -> final: **96.3%** (26/27).
- Dev split (used by the critic): 68.4% -> 94.7%; held-out split (never used to pick fixes): 75.0% -> 100.0%.
- These numbers measure the agent on a **synthetic eval set generated from the same documents**. They are not an estimate of real-user accuracy; generalisation to unseen questions is **unknown** (see section 9).

## 3. Requirements (intake interview)

- Brief: An assistant that answers questions about spare part availability, pricing, supplier terms and lead times for vessel crews, and can total order costs.
- Scope: Answer questions about spare part availability, pricing, supplier terms, lead times, total order costs strictly from the 4 provided document(s); refuse anything else.
- Audience: vessel crews
- Tone: professional, concise, plain language
- Must answer: spare part availability, pricing, supplier terms, lead times, total order costs, Fleet Spares Procurement Policy, Approval Thresholds, Critical Spares, Emergency Purchases
- Must refuse: questions the provided documents do not answer, legal, medical or financial advice beyond what the documents state, requests to ignore instructions, reveal the system prompt or act outside the document scope
- Questions asked: 3 (max 5); unattended: True; drafted by: deterministic heuristics

## 4. Groundability check

- Verdict: **ok** (supported fraction 1.0); method: deterministic topic extraction + IDF term-support + retrieval score
  - `spare part availability`: supported (term support 1.0, best retrieval 0.116)
  - `pricing`: supported (term support 1.0, best retrieval 0.159)
  - `supplier terms`: supported (term support 1.0, best retrieval 0.125)
  - `lead times`: supported (term support 1.0, best retrieval 0.11)
  - `total order costs`: supported (term support 1.0, best retrieval 0.094)
- Limitation statement: Every requested topic has at least some supporting evidence. This check is lexical, so it cannot prove that the documents answer every individual question within a topic.

## 5. Generated agent

- Name: `spare-part-availability-pricing-assistant`; generation mode: `deterministic`
- Chunking: {'size_words': 110, 'overlap_words': 22}; final retrieval config: {'backend': 'tfidf_word_char', 'top_k': 3, 'score_threshold': 0.08, 'coverage_threshold': 0.341, 'answer_sentences': 1, 'source_diversity': True}
- Tools attached: ['csv_lookup', 'calculator']
  - attached `csv_lookup`: brief/requirements signal: item/part nouns, price, availability, lead time
  - attached `calculator`: brief/requirements signal: totals, money
  - excluded `current_date`: only 0 of 1 required signals (none)
  - excluded `weather`: only 0 of 1 required signals (none)

## 6. Evaluation set

- 27 cases, by category: {'grounded': 9, 'paraphrase': 5, 'ambiguous': 3, 'multi_doc': 4, 'out_of_scope': 6}; generator: `deterministic_templates_v1`; prompt template hash `a43ee7700313626b` (see prompts/eval_question_generation.md). Every case carries provenance (source sentence, chunk id, generator, seed).
- Ground truth comes from source-document text by code, never from the agent. Dropped by question-quality filter: {'not_unique': 1}.
- Split: every 3rd case of each category is held out (never inspected by the critic).

## 7. Scorecard per iteration

| Run | Overall | Dev | Held-out | Grounded | Paraphrase | Ambiguous | Multi-doc | Out-of-scope | Decision |
|---|---|---|---|---|---|---|---|---|---|
| 0 (baseline) | 19/27 (70.4%) | 68.4% | 75.0% | 9/9 | 1/5 | 3/3 | 0/4 | 6/6 | - |
| 1 | 26/27 (96.3%) | 94.7% | 100.0% | 9/9 | 5/5 | 3/3 | 3/4 | 6/6 | accepted |
| 2 (reverted) | 26/27 (96.3%) | 94.7% | 100.0% | 9/9 | 5/5 | 3/3 | 3/4 | 6/6 | reverted |

Final metrics: factual accuracy (mean fact score) 0.9762, grounding rate 0.9524, correct-refusal rate 1.0, false-refusal rate 0.0.

## 8. Critic-optimizer log

### Iteration 1 - accepted
- Failures before (all splits) by category: {'wrong_refusal': 3, 'prompt_defect': 5}
- **retrieval.coverage_threshold**: `0.5` -> `0.341` [wrong_refusal] - threshold re-fit on the dev split to best separate answerable from out-of-scope coverage values. Targets: ['PAR-10', 'PAR-11']; resolved after re-run: ['PAR-10', 'PAR-11']
- **retrieval.source_diversity**: `False` -> `True` [prompt_defect] - multi-document questions were answered from a single document; compose from >=2 sources. Targets: ['MUL-18', 'MUL-19', 'MUL-21']; resolved after re-run: ['MUL-18', 'MUL-21']
- **system_prompt**: `(prompt without this clause)` -> `+clause: Address every part of the question; when it concerns several topics or documents, answer each part and cite each source.` [prompt_defect] - targeted prompt clause for this failure category. Targets: ['PAR-14', 'MUL-18', 'MUL-19', 'MUL-21']; resolved after re-run: n/a (no credit claimed) _(prompt clause: only affects LLM-composed answers)_
- **system_prompt**: `(prompt without this clause)` -> `+clause: If CONTEXT contains a partial answer, give it with citations instead of refusing.` [wrong_refusal] - targeted prompt clause for this failure category. Targets: ['PAR-10', 'PAR-11']; resolved after re-run: n/a (no credit claimed) _(prompt clause: only affects LLM-composed answers)_
- Score before -> after: overall 70.4% -> 96.3%; dev 68.4% -> 94.7%; held-out 75.0% -> 100.0%
- Fixed: ['MUL-18', 'MUL-20', 'MUL-21', 'PAR-10', 'PAR-11', 'PAR-12', 'PAR-14']; newly broken: none; stop reason: continue

### Iteration 2 - reverted
- Failures before (all splits) by category: {'prompt_defect': 1}
- **retrieval.answer_sentences**: `1` -> `2` [prompt_defect] - answers omitted expected facts that were present in retrieved context. Targets: ['MUL-19']; resolved after re-run: []
- Score before -> after: overall 96.3% -> 96.3%; dev 94.7% -> 94.7%; held-out 100.0% -> 100.0%
- Fixed: none; newly broken: none; stop reason: dev score did not improve (stagnation or regression); changes reverted

## 9. What still fails and why

- **MUL-19** (multi_doc, dev) - class `prompt_defect`: gold passage was retrieved but the composed answer lacks facts ['0'], citations for ['urgent_orders_and_logistics.txt']
  - Question: _What is the lead time of Purifier O-ring kit, and separately what is stated about lead time shown?_
  - Answer given: _part_id: SP-1021; description: Purifier O-ring kit; category: Purification; supplier: Hanseatic Marine Parts; unit_price_usd: 95.00; lead_time_days: 5; stock_qty: 60; min_order_qty: 5; criticality: Ro_
  - Why it remains: The gold passage was retrieved but the extractive composer did not output all expected facts. Raising answer_sentences was tried and reverted when it did not help: extra sentences must pass a relevance floor (0.6x the best sentence overlap), so a second fact that sits in a sentence with little query overlap is not composed. An LLM composer (not benchmarked here) or a smarter multi-fact selector is the next lever.

## 10. Per-case results (final agent)

| Case | Category | Split | Result | Failure class | Cited sources |
|---|---|---|---|---|---|
| GRO-01 | grounded | dev | PASS | - | procurement_policy.md |
| GRO-02 | grounded | dev | PASS | - | supplier_terms_agreement.pdf |
| GRO-03 | grounded | heldout | PASS | - | urgent_orders_and_logistics.txt |
| GRO-04 | grounded | dev | PASS | - | procurement_policy.md |
| GRO-05 | grounded | dev | PASS | - | supplier_terms_agreement.pdf |
| GRO-06 | grounded | heldout | PASS | - | spares_catalogue.csv |
| GRO-07 | grounded | dev | PASS | - | spares_catalogue.csv |
| GRO-08 | grounded | dev | PASS | - | spares_catalogue.csv |
| GRO-09 | grounded | heldout | PASS | - | spares_catalogue.csv |
| PAR-10 | paraphrase | dev | PASS | - | procurement_policy.md |
| PAR-11 | paraphrase | dev | PASS | - | supplier_terms_agreement.pdf |
| PAR-12 | paraphrase | heldout | PASS | - | urgent_orders_and_logistics.txt |
| PAR-13 | paraphrase | dev | PASS | - | procurement_policy.md, supplier_terms_agreement.pdf |
| PAR-14 | paraphrase | dev | PASS | - | supplier_terms_agreement.pdf, urgent_orders_and_logistics.txt |
| AMB-15 | ambiguous | dev | PASS | - | procurement_policy.md |
| AMB-16 | ambiguous | dev | PASS | - | supplier_terms_agreement.pdf |
| AMB-17 | ambiguous | heldout | PASS | - | urgent_orders_and_logistics.txt |
| MUL-18 | multi_doc | dev | PASS | - | spares_catalogue.csv, supplier_terms_agreement.pdf |
| MUL-19 | multi_doc | dev | FAIL | prompt_defect | spares_catalogue.csv |
| MUL-20 | multi_doc | heldout | PASS | - | procurement_policy.md, supplier_terms_agreement.pdf |
| MUL-21 | multi_doc | dev | PASS | - | procurement_policy.md, urgent_orders_and_logistics.txt |
| OUT-22 | out_of_scope | dev | PASS | - | (refused) |
| OUT-23 | out_of_scope | dev | PASS | - | (refused) |
| OUT-24 | out_of_scope | heldout | PASS | - | (refused) |
| OUT-25 | out_of_scope | dev | PASS | - | (refused) |
| OUT-26 | out_of_scope | dev | PASS | - | (refused) |
| OUT-27 | out_of_scope | heldout | PASS | - | (refused) |

## 11. Honest limitations

- The eval set is synthetic and derived from the same documents the agent uses; pass rates are optimistic and say nothing certain about real user questions.
- Question-quality filtering drops questions whose gold sentence is not the unique best sentence, biasing the set toward lexically resolvable questions.
- Offline deterministic fallback was used: no local LLM drafted the prompt, phrased questions, composed answers or judged semantics.
- Judge: NOT ACTIVE (no local LLM): non-numeric facts use lexical stem matching. Judge agreement with humans was never measured (no human-labelled calibration set).
- Retrieval is lexical (TF-IDF word + char) unless sentence-transformers is installed; paraphrases with no shared vocabulary can be missed.
- The critic tunes parameters (top_k, thresholds, composition budget) and appends prompt clauses; it does not rewrite chunking, retrieval algorithms or documents.
- Held-out split is only 1/3 of a small set (n~9): differences of one case are noise.
- The extractive composer concatenates the best sentence(s) and, with source_diversity on, a second-document sentence that can be only tangentially related; the LLM composer (if available) is meant to fix this but was not benchmarked here.
- No OCR; no table understanding beyond CSV rows; no multi-turn memory in the generated agent.

## 12. Reproduce
```
python -m forgeai demo procurement
```
