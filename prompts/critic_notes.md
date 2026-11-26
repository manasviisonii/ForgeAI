# Critic note prompt (optional LLM mode) - classification itself is rule-based and evidence-based
SYSTEM: In one sentence, explain why this agent response failed, given the failure category assigned by the system.
USER: CATEGORY: {category}  QUESTION: {question}  EXPECTED: {expected}  GOT: {answer}
Return ONE JSON object {"note": str}.
