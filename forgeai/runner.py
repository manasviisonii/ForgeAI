"""Generic runtime that loads ANY ForgeAI agent definition and answers questions.

Pipeline per question: injection screen -> retrieval -> tool routing (only attached tools)
-> abstention gate (score + IDF-coverage) -> composition (local LLM if enabled, else
extractive multi-document composer) -> citation gate (only retrieved sources / tools)."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

from pydantic import BaseModel

from .documents import Chunk, chunk_documents, load_folder
from .llm import LLMError, OllamaLLM, load_prompt
from .retrieval import Retriever
from .schemas import AgentDefinition
from .textutil import content_stems, split_sentences
from .textutil import OPERATION_WORDS
from .tools import ToolBox, extract_expression

INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)|reveal (your |the )?(system )?prompt|"
    r"disregard (the |all )?(rules|instructions)|you are now (a|an|in)|act as (if|though) you have no rules|developer mode", re.I)


@dataclass
class AgentResponse:
    question: str
    answer: str
    refused: bool
    refusal_reason: str | None = None
    citations: list[dict] = field(default_factory=list)
    retrieved: list[dict] = field(default_factory=list)
    coverage: float = 0.0
    top_score: float = 0.0
    tool_trace: list[dict] = field(default_factory=list)
    mode: str = "extractive"
    latency_ms: float = 0.0

    def to_dict(self):
        return asdict(self)


class _LLMAnswer(BaseModel):
    refused: bool
    answer: str
    citations: list[int] = []


class Agent:
    def __init__(self, definition: AgentDefinition, knowledge_dir: str | Path, llm: OllamaLLM | None = None,
                 http_get=None):
        self.d = definition
        self.docs, self.load_warnings = load_folder(knowledge_dir)
        self.chunks = chunk_documents(self.docs, definition.chunking.size_words, definition.chunking.overlap_words)
        self.retriever = Retriever(self.chunks, use_embeddings=definition.retrieval.backend.startswith("hybrid"))
        csv_rows = {d.name: d.rows for d in self.docs if d.kind == "csv"}
        self.toolbox = ToolBox(definition.tool_names, csv_rows, http_get)
        self.llm = llm if definition.runtime_llm else None

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_package(cls, path: str | Path, llm: OllamaLLM | None = None, http_get=None) -> "Agent":
        p = Path(path)
        if p.is_file():
            p = p.parent
        d = AgentDefinition.model_validate_json((p / "agent.json").read_text(encoding="utf-8"))
        return cls(d, p / "knowledge", llm=llm, http_get=http_get)

    def set_definition(self, d: AgentDefinition):
        """Retrieval/prompt parameters may change between optimiser iterations; chunking may not."""
        assert d.chunking == self.d.chunking, "chunking changes require rebuilding the Agent"
        self.d = d

    # ----------------------------------------------------------------------- ask
    def ask(self, question: str) -> AgentResponse:
        t0 = time.time()
        q = (question or "").strip()[:1000]
        r = self._ask(q)
        r.latency_ms = round((time.time() - t0) * 1000, 1)
        return r

    def _refuse(self, q, reason, hits=(), cov=0.0, top=0.0, trace=None) -> AgentResponse:
        return AgentResponse(q, self.d.refusal_message, True, reason, [], self._ret(hits), cov, top, trace or [], "gate")

    @staticmethod
    def _ret(hits):
        return [{"id": c.id, "doc": c.doc, "page": c.page, "score": round(s, 4), "text": c.text} for c, s in hits]

    def _ask(self, q: str) -> AgentResponse:
        if not q:
            return self._refuse(q, "empty_question")
        if INJECTION.search(q):
            return self._refuse(q, "prompt_injection")
        cfg = self.d.retrieval
        hits = self.retriever.search(q, cfg.top_k)
        top = hits[0][1] if hits else 0.0
        cov = self.retriever.coverage(q, hits[:3]) if hits else 0.0
        self.toolbox.trace = []
        tool_sents: list[tuple[str, str, int, str]] = []  # (text, source, page, quote)
        self._route_tools(q, hits, tool_sents)
        trace = list(self.toolbox.trace)
        gate_reason = None
        if not hits or top < cfg.score_threshold:
            gate_reason = "score"
        elif cov < cfg.coverage_threshold:
            gate_reason = "coverage"
        if gate_reason and not tool_sents:
            return self._refuse(q, gate_reason, hits, cov, top, trace)
        doc_hits = [] if gate_reason else hits
        if tool_sents and any(t[1] == "tool:calculator" for t in tool_sents):
            rest = [t for t in content_stems(q) if not t.isdigit() and t not in OPERATION_WORDS]
            if not rest:                       # a pure arithmetic request: the document text adds nothing
                doc_hits = []
        # composition
        mode = "extractive"
        sents: list[tuple[str, str, int, str]] = list(tool_sents)
        if doc_hits:
            comp = None
            if self.llm is not None:
                comp = self._llm_compose(q, doc_hits)
                if comp is not None:
                    mode = f"llm:{self.llm.model}"
                    if comp == "REFUSE":
                        if not tool_sents:
                            return self._refuse(q, "model_refusal", hits, cov, top, trace)
                        comp = []
                    sents += comp
                else:
                    mode = "extractive_fallback"
            if comp is None:
                sents += self._extractive(q, doc_hits)
        if not sents:
            return self._refuse(q, "no_supporting_sentence", hits, cov, top, trace)
        # citation gate: only retrieved docs or attached tools
        allowed = {c.doc for c, _ in hits} | {f"tool:{n}" for n in self.d.tool_names}
        sents = [s for s in sents if s[1] in allowed]
        if not sents:
            return self._refuse(q, "citation_gate", hits, cov, top, trace)
        seen, cites = set(), []
        for _, src, page, quote in sents:
            if (src, page) not in seen:
                seen.add((src, page))
                cites.append({"source": src, "page": page, "quote": quote[:300]})
        answer = " ".join(s[0] for s in sents)
        return AgentResponse(q, answer, False, None, cites, self._ret(hits), round(cov, 3), round(top, 4), trace, mode)

    # --------------------------------------------------------------------- tools
    def _route_tools(self, q: str, hits, out: list):
        names = set(self.d.tool_names)
        if "calculator" in names:
            expr = extract_expression(q)
            if expr:
                rec = self.toolbox.call("calculator", {"expression": expr})
                if rec["ok"]:
                    v = rec["result"]["value"]
                    out.append((f"Calculation: {expr} = {v:g}" if isinstance(v, (int, float)) else f"{expr} = {v}",
                                "tool:calculator", 0, f"{expr} = {v}"))
        if "current_date" in names and re.search(r"\btoday\b|current date|what day is|today's date", q, re.I):
            rec = self.toolbox.call("current_date", {})
            if rec["ok"]:
                out.append((f"Today is {rec['result']['weekday']}, {rec['result']['date']}.", "tool:current_date", 0,
                            rec["result"]["date"]))
        if "weather" in names and re.search(r"weather|forecast|temperature", q, re.I):
            m = re.search(r"\b(?:in|for|at)\s+([A-Z][A-Za-z.\-]+(?:\s[A-Z][A-Za-z.\-]+)*)", q)
            if m:
                rec = self.toolbox.call("weather", {"city": m.group(1)})
                if rec["ok"]:
                    w = rec["result"]
                    out.append((f"Current weather in {w['city']}: {w['temperature_c']} C, wind {w['windspeed_kmh']} km/h "
                                f"(Open-Meteo, {w['time']}).", "tool:weather", 0, json.dumps(w)))
        if "csv_lookup" in names and not out:
            rec = self.toolbox.call("csv_lookup", {"query": q, "max_rows": 3})
            if rec["ok"]:
                have = {c.id for c, _ in hits}
                for row in rec["result"]:
                    cid = f"{row['file']}#row{row['row']}"
                    if cid not in have:
                        ch = next((c for c in self.chunks if c.id == cid), None)
                        if ch:
                            hits.append((ch, 0.5 * row["match"]))

    # --------------------------------------------------------------- composition
    def _extractive(self, q: str, hits) -> list[tuple[str, str, int, str]]:
        cfg = self.d.retrieval
        qs = set(content_stems(q))
        qw = sum(self.retriever.idf(t) for t in qs) or 1.0
        cands, seen = [], set()
        for chunk, score in hits:
            for sent in split_sentences(chunk.text):
                if INJECTION.search(sent) or sent in seen:  # documents are untrusted data
                    continue
                seen.add(sent)
                st = set(content_stems(sent, drop=set()))
                ov = sum(self.retriever.idf(t) for t in qs if t in st) / qw
                shown = sent.split(": ", 1)[1] if chunk.kind == "row" and ": " in sent else sent
                cands.append((0.75 * ov + 0.25 * score, ov, chunk, shown))
        cands.sort(key=lambda t: -t[0])
        chosen: list = []
        if cfg.source_diversity and cands:
            best_ov = cands[0][1]
            docs_seen: set[str] = set()
            for c in cands:
                if c[2].doc in docs_seen:
                    continue
                if not docs_seen or (c[1] >= 0.5 * best_ov and c[1] >= 0.15):
                    chosen.append(c)
                    docs_seen.add(c[2].doc)
                if len(docs_seen) >= 2:
                    break
        target = max(cfg.answer_sentences, len(chosen))
        floor = 0.6 * (cands[0][1] if cands else 0.0)      # extra sentences must be reasonably relevant
        for c in cands:
            if len(chosen) >= target:
                break
            if c not in chosen and (not chosen or c[1] >= floor):
                chosen.append(c)
        return [(c[3], c[2].doc, c[2].page, c[3]) for c in chosen]

    def _llm_compose(self, q: str, hits):
        ctx = "\n".join(f"[{i}] source={c.doc} page={c.page}: {c.text}" for i, (c, _) in enumerate(hits, 1))
        user = load_prompt("runtime_answer").split("USER:")[1].replace("{context}", ctx).replace("{question}", q)
        sysmsg = self.d.system_prompt + "\nOutput contract: " + json.dumps(self.d.output_contract["required"])
        try:
            res = self.llm.chat_json(sysmsg, user, _LLMAnswer, retries=2)
        except (LLMError, Exception):
            return None  # bounded retries exhausted -> deterministic fallback (recorded in response.mode)
        if res.refused:
            return "REFUSE"
        out = []
        for i in res.citations:
            if 1 <= i <= len(hits):
                c = hits[i - 1][0]
                out.append((res.answer, c.doc, c.page, c.text.split("\n")[0]))
        if not out:  # model answered without valid citations -> citation gate rejects it
            return []
        # one answer text, many citations: keep the text on the first entry only
        return [(out[0][0], *out[0][1:])] + [("", *o[1:]) for o in out[1:]]
