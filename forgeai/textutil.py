"""Tokenisation, light stemming, sentence splitting and numeric-fact extraction.

Everything here is deterministic and dependency-free so that retrieval, judging and
groundability checks behave identically on every machine.
"""
from __future__ import annotations

import re

STOP = set(
    """a an the and or of to in on for with at by from is are was were be been being it its this that
    these those as if then than so such not no nor do does did done doing have has had can could may might
    must shall should will would i you he she we they me my your our their them his her what which who whom
    whose when where why how about into over under between during per also any all each both few more most
    other some only own same too very s t just there here up out off""".split()
)
# words that are question scaffolding rather than topic content
GENERIC_Q = set(
    """tell say says said according explain describe state mention please give list document documents
    file files rule rules regarding stated say much many""".split()
)

_NUM_COMMA = re.compile(r"(?<=\d),(?=\d{3}\b)")
_TOKEN = re.compile(r"[a-z0-9]+(?:\.\d+)?")


def norm_text(text: str) -> str:
    return _NUM_COMMA.sub("", text)


def stem(w: str) -> str:
    if w.isdigit() or "." in w:
        return w
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(norm_text(text).lower())


def content_stems(text: str, drop: set[str] | None = None) -> list[str]:
    drop = GENERIC_Q if drop is None else drop
    return [
        stem(t)
        for t in tokenize(text)
        if t not in STOP and t not in drop and (len(t) > 1 or t.isdigit())
    ]


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for line in text.split("\n"):
        line = line.strip(" -*\u2022\t")
        if not line:
            continue
        for s in _SENT.split(line):
            s = s.strip()
            if s:
                out.append(s)
    return out


# ---------------------------------------------------------------- numeric facts
_UNIT = r"(?:%|(?:percent|days?|weeks?|months?|years?|hours?|hrs?|minutes?|usd|eur|inr|kg|units?|pcs|pieces|knots?)(?![A-Za-z]))"
_NUM = re.compile(
    r"(?P<cur>[$\u20ac\u00a3\u20b9])?\s?(?<![\w\-/.])(?P<num>\d+(?:\.\d+)?)\s?(?:(?:working|business|calendar)\s)?(?P<unit>"
    + _UNIT
    + r")?",
    re.I,
)
_CUR = {"$": "usd", "\u20ac": "eur", "\u00a3": "gbp", "\u20b9": "inr"}
CURRENCY_UNITS = {"usd", "eur", "gbp", "inr", "pct"}


def _norm_num(s: str) -> str:
    f = float(s)
    return str(int(f)) if f.is_integer() else str(f)


_MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
_TIME = re.compile(r"(?<![\w:])(\d{1,2}:\d{2})(?![\d:])")


def numeric_facts(sentence: str) -> list[dict]:
    s = norm_text(re.sub(r"^\s*\d+[.)]\s+", "", sentence))
    facts = []
    for m in _TIME.finditer(s):
        facts.append({"num": m.group(1), "unit": "time", "raw": m.group(1)})
    s = _TIME.sub(" ", s)
    for m in _NUM.finditer(s):
        around_after = s[m.end(): m.end() + 12].lower().strip()
        around_before = s[max(0, m.start() - 12): m.start()].lower().strip()
        if re.match(_MONTHS, around_after) or re.search(_MONTHS + r"$", around_before):
            continue  # calendar day-of-month, not a policy quantity
        unit = None
        if m.group("cur"):
            unit = _CUR[m.group("cur")]
        elif m.group("unit"):
            u = m.group("unit").lower()
            unit = "pct" if u in ("%", "percent") else stem(u)
        facts.append({"num": _norm_num(m.group("num")), "unit": unit, "raw": m.group(0).strip()})
    return facts


def answer_numbers(text: str) -> set[str]:
    return {f["num"] for f in numeric_facts(text)}


def humanize(name: str) -> str:
    stem_ = re.sub(r"\.[A-Za-z0-9]+$", "", name.split("/")[-1])
    return re.sub(r"[_\-]+", " ", stem_).strip()


# ------------------------------------------------------------------ equivalence
# Small, generic English synonym groups (stems) used ONLY by the groundability guard so that a
# brief saying "pricing" is not flagged unsupported when the documents say "cost". Not domain-tuned.
_EQUIV_GROUPS = [
    {"pric", "cost", "charg", "fee", "rate", "amount"},
    {"availab", "availabl", "availability", "stock", "inventory", "inventor"},
    {"deliver", "shipment", "ship", "dispatch", "freight"},
    {"leave", "leav", "absence", "vacation", "holiday"},
    {"pay", "salary", "wage", "compensat", "remuneration"},
    {"warrant", "guarante"},
    {"return", "refund"},
    {"supplier", "vendor"},
    {"approv", "authoris", "authoriz", "permission"},
    {"remote", "home", "hybrid"},
    {"term", "condition", "clause", "agreement"},
]
EQUIV: dict[str, set[str]] = {}
for _g in _EQUIV_GROUPS:
    for _w in _g:
        EQUIV.setdefault(_w, set()).update(_g)
# words that name an *operation* the agent performs, not a topic the documents must contain
OPERATION_WORDS = {"total", "sum", "subtotal", "calculat", "comput", "convert", "count", "estimat", "compar"}
