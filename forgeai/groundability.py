"""Groundability guard (requirements stage). Extract what the brief asks the agent to know,
then test each requested topic against the evidence with two independent signals:
  * IDF-weighted term support: do the topic's distinctive words exist in the corpus at all?
  * best retrieval score of the topic phrase against the chunk index.
Unseen distinctive vocabulary (e.g. 'HR' in a procurement-only folder) yields low support,
so the topic is flagged unsupported. The LLM (if present) only *extracts* topics; the
support verdict is always computed by code."""
from __future__ import annotations

import re

from pydantic import BaseModel

from .llm import OllamaLLM, load_prompt
from .retrieval import Retriever
from .schemas import GroundabilityReport, TopicCheck
from .textutil import content_stems
from .tools import SIGNALS

SCAFFOLD = set("""i we need want would like require an a the ai assistant agent chatbot bot that which can could should will
answer answers answering help helps helping handle handles explain explains tell tells questions question queries query
about on regarding with also and or to be able give provide support supports please build create make my our""".split())
REQUEST_WORDS = set("""answer answers answering help helps helping explain explains explaining tell tells handle handles handling
understand understanding know learn find for cover covers covering about regarding concerning advise advises guide guides support supports provide provides give gives""".split())
PEOPLE = re.compile(r"^(staff|team|teams|crew|crews|people|public|personnel|users?|customers?|clients?|hires?|members?|owners?|residents?|visitors?|patients?|students?|learners?|\w+(ers|ors|ists|ees|ants|ents|ians|ors|hires|members|owners))$", re.I)
AUDIENCE_RE = re.compile(r"\bfor\s+([^,.;]+?)(?=\s+and\s+(?:can|that|which|also)\b|[,.;]|$)", re.I)


def extract_audience(brief: str) -> str | None:
    m = list(AUDIENCE_RE.finditer(brief))
    if m:
        toks = []
        for t in m[-1].group(1).split():            # audience ends where the request starts ("... explaining", "... about")
            if t.lower() in REQUEST_WORDS or t.lower().endswith("ing") and len(t) > 5:
                break
            toks.append(t)
        cand = " ".join(toks).strip()
        if 1 <= len(cand.split()) <= 5 and PEOPLE.search(cand.split()[-1]):
            return cand
    return None


def extract_topics(brief: str) -> list[str]:
    text = brief.strip()
    aud = extract_audience(text)
    if aud:
        text = re.sub(r"\bfor\s+" + re.escape(aud), "", text, flags=re.I)
    clauses = re.split(r"[,;:]|\band\b|\bor\b|\.\s", text)
    topics: list[str] = []
    for cl in clauses:
        toks = [t for t in cl.split() if re.search(r"[A-Za-z0-9]", t)]
        # keep only what follows the LAST request verb / preposition ("... that answers X", "... about X")
        for i in range(len(toks) - 1, -1, -1):
            if toks[i].lower() in REQUEST_WORDS and i < len(toks) - 1:
                toks = toks[i + 1:]
                break
        while toks and toks[0].lower().strip("'\"") in SCAFFOLD:
            toks.pop(0)
        while toks and toks[-1].lower().strip(".'\"") in SCAFFOLD:
            toks.pop()
        phrase = " ".join(toks).strip(" .")
        if phrase and content_stems(phrase):
            topics.append(phrase)
    seen, out = set(), []
    for t in topics:
        if t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


class _Topics(BaseModel):
    topics: list[str]


def analyze(brief: str, retriever: Retriever, llm: OllamaLLM | None = None,
            extra_topics: list[str] | None = None) -> GroundabilityReport:
    topics = extract_topics(brief)
    method = "deterministic topic extraction + IDF term-support + retrieval score"
    if llm is not None:
        try:
            res = llm.chat_json("You extract requested capabilities.",
                                load_prompt("groundability_topics").split("USER:")[1].replace("{brief}", brief),
                                _Topics)
            for t in res.topics[:10]:
                if t.lower() not in {x.lower() for x in topics}:
                    topics.append(t)
            method = f"LLM ({llm.model}) topic extraction merged with deterministic extraction; support verdict computed by code"
        except Exception as exc:
            method += f" (LLM extraction failed: {type(exc).__name__}; deterministic only)"
    for t in extra_topics or []:
        if t.lower() not in {x.lower() for x in topics}:
            topics.append(t)
    checks: list[TopicCheck] = []
    for t in topics:
        served = [n for n in ("weather", "current_date", "calculator")
                  if any(re.search(pat, t.lower()) for pat, _ in SIGNALS[n])]
        if served and not any(re.search(pat, t.lower()) for pat, _ in SIGNALS["csv_lookup"]):
            checks.append(TopicCheck(topic=t, term_support=1.0, best_retrieval_score=0.0, status="supported",
                                     evidence=[f"tool:{served[0]} (capability served by a tool, not by the documents)"]))
            continue
        ts, best = retriever.term_support(t)
        if ts >= 0.7 and best >= 0.06:
            status = "supported"
        elif ts >= 0.4 and best >= 0.03:
            status = "partial"
        else:
            status = "unsupported"
        ev = [c.id for c, _ in retriever.search(t, 2)] if status != "unsupported" else []
        checks.append(TopicCheck(topic=t, term_support=round(ts, 3), best_retrieval_score=round(best, 3),
                                 status=status, evidence=ev))
    n = max(len(checks), 1)
    frac = sum(1.0 if c.status == "supported" else 0.5 if c.status == "partial" else 0 for c in checks) / n
    uns = [c.topic for c in checks if c.status == "unsupported"]
    par = [c.topic for c in checks if c.status == "partial"]
    if not checks:
        verdict = "warn"
    elif frac < 0.34:
        verdict = "blocked"
    elif uns or par:
        verdict = "warn"
    else:
        verdict = "ok"
    if uns or par:
        stmt = ("The provided documents do not (fully) support: "
                + "; ".join([f"'{u}' (no evidence)" for u in uns] + [f"'{p}' (thin evidence)" for p in par])
                + ". The agent will refuse these rather than guess; add documents that cover them to enable answers.")
    else:
        stmt = ("Every requested topic has at least some supporting evidence. This check is lexical, so it cannot "
                "prove that the documents answer every individual question within a topic.")
    if not checks:
        stmt = "No requested topics could be extracted from the brief; groundability could not be assessed."
    return GroundabilityReport(verdict=verdict, topics=checks, unsupported=uns, partial=par,
                               supported_fraction=round(frac, 3), limitation_statement=stmt, method=method)
