from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from .tools import TOOL_WHITELIST


class InterviewTurn(BaseModel):
    key: str
    question: str
    default: str
    answer: str
    source: Literal["brief_derived", "user", "unattended_default"]


class TopicCheck(BaseModel):
    topic: str
    term_support: float
    best_retrieval_score: float
    status: Literal["supported", "partial", "unsupported"]
    evidence: list[str] = []


class GroundabilityReport(BaseModel):
    verdict: Literal["ok", "warn", "blocked"]
    topics: list[TopicCheck]
    unsupported: list[str]
    partial: list[str]
    supported_fraction: float
    limitation_statement: str
    method: str


class Requirements(BaseModel):
    brief: str
    scope: str
    audience: str
    tone: str
    must_answer: list[str]
    must_refuse: list[str]
    unsupported_topics: list[str] = []
    limitations: list[str] = []
    interview: list[InterviewTurn] = []
    unattended: bool = False
    document_inventory: list[dict] = []
    groundability: Optional[GroundabilityReport] = None
    drafted_by: str = "deterministic heuristics"


class ToolAttachment(BaseModel):
    name: str
    reason: str


class RetrievalConfig(BaseModel):
    backend: str = "tfidf_word_char"
    top_k: int = Field(3, ge=1, le=12)
    score_threshold: float = Field(0.08, ge=0, le=1)       # abstain if best chunk score below
    coverage_threshold: float = Field(0.5, ge=0, le=1)      # abstain if IDF-weighted query coverage below
    answer_sentences: int = Field(1, ge=1, le=5)
    source_diversity: bool = False                          # force best sentence from >=2 documents


class ChunkingConfig(BaseModel):
    size_words: int = Field(120, ge=30, le=500)
    overlap_words: int = Field(24, ge=0, le=200)


class AgentDefinition(BaseModel):
    schema_version: str = "1.0"
    name: str
    description: str
    generation_mode: str                   # "llm:<model>" or "deterministic"
    system_prompt: str
    prompt_clauses_added: list[str] = []
    chunking: ChunkingConfig
    retrieval: RetrievalConfig
    tools: list[ToolAttachment] = []
    tool_selection_excluded: list[dict] = []
    output_contract: dict
    refusal_message: str
    requirements_summary: dict
    knowledge_files: list[dict]
    limitations: list[str] = []
    runtime_llm: bool = False              # whether the runner should call a local LLM to compose answers

    @field_validator("tools")
    @classmethod
    def _whitelist(cls, v):
        for t in v:
            if t.name not in TOOL_WHITELIST:
                raise ValueError(f"tool '{t.name}' is not whitelisted")
        return v

    @property
    def tool_names(self) -> list[str]:
        return [t.name for t in self.tools]


OUTPUT_CONTRACT = {
    "type": "object",
    "required": ["answer", "refused", "citations"],
    "properties": {
        "answer": {"type": "string", "description": "Grounded answer, or the refusal message when refused."},
        "refused": {"type": "boolean"},
        "citations": {"type": "array", "items": {"type": "object",
                     "required": ["source", "page", "quote"],
                     "properties": {"source": {"type": "string"}, "page": {"type": "integer"},
                                    "quote": {"type": "string"}}}},
    },
    "rules": ["Every non-refused answer cites >=1 source file that retrieval actually returned.",
              "Sources outside the retrieved set are stripped by the citation gate.",
              "Unsupported questions return refused=true and no citations."],
}


class EvalCase(BaseModel):
    id: str
    category: Literal["grounded", "paraphrase", "ambiguous", "multi_doc", "out_of_scope"]
    question: str
    should_refuse: bool
    expected_facts: list[dict] = []        # {"type":"numeric"|"term","num","unit","text"}
    expected_sources: list[str] = []
    split: Literal["dev", "heldout"] = "dev"
    provenance: dict
