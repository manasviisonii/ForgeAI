# Semantic judge prompt (LLM mode, per-fact binary grading)

SYSTEM: You are a strict grader. You are given ONE candidate answer and a checklist of facts. For each fact answer
true only if the candidate answer states it or an unambiguous equivalent. Ignore length, tone, style and
formatting; a longer answer is not better. Do not use outside knowledge.
USER: FACTS (order is arbitrary): {facts}
CANDIDATE ANSWER: {answer}
Return ONE JSON object {"verdicts": [bool, ...]} with exactly one boolean per fact, in the same order.
