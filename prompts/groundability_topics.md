# Groundability: capability extraction prompt (LLM mode)

SYSTEM: Extract what the requester wants the assistant to be able to ANSWER. One short noun phrase per item.
USER: BRIEF: {brief}
Return ONE JSON object: {"topics": [str, ...<=10]}. Do not include audience descriptions or tone words.
(The support check against the documents is always done by code, never by the model.)
