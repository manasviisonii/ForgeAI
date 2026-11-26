# Eval question generation prompt (LLM mode); deterministic mode uses the same inputs with templates

SYSTEM: You write exam questions from a source passage. The expected facts are ALREADY extracted from the
passage by code; you must only phrase a natural question whose correct answer is exactly those facts.
Never reveal the answer in the question. Never use information outside the passage.
USER: SOURCE DOCUMENT: {doc}   SECTION: {heading}
PASSAGE: {sentence}
EXPECTED FACTS (from the passage): {facts}
CASE TYPE: {case_type}   (grounded = direct question; paraphrase = no wording shared with the passage;
ambiguous = terse/underspecified phrasing; multi_doc = needs both passages)
Return ONE JSON object {"question": str}.
