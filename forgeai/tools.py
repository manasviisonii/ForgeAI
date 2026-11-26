"""Whitelisted tool registry: csv_lookup, calculator (AST, no eval), current_date,
weather (keyless Open-Meteo). Argument validation, timeouts, safe errors, invocation traces.
Also the context-based tool *selection* logic used by the generator."""
from __future__ import annotations

import ast
import datetime as dt
import operator as op
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FTimeout
from typing import Callable

import requests

from .textutil import content_stems

TOOL_WHITELIST = ("csv_lookup", "calculator", "current_date", "weather")


class ToolError(ValueError):
    pass


# --------------------------------------------------------------------- calculator
_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Mod: op.mod, ast.FloorDiv: op.floordiv, ast.Pow: op.pow}
_CALC_OK = re.compile(r"^[0-9+\-*/().%\s]+$")


def _ev(node, depth: int = 0):
    if depth > 25:
        raise ToolError("expression too deeply nested")
    if isinstance(node, ast.Expression):
        return _ev(node.body, depth + 1)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _ev(node.operand, depth + 1)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        a, b = _ev(node.left, depth + 1), _ev(node.right, depth + 1)
        if isinstance(node.op, ast.Pow) and (abs(b) > 10 or abs(a) > 1e6):
            raise ToolError("exponent too large")
        if isinstance(node.op, (ast.Div, ast.Mod, ast.FloorDiv)) and b == 0:
            raise ToolError("division by zero")
        return _BIN[type(node.op)](a, b)
    raise ToolError(f"unsupported expression element: {type(node).__name__}")


def safe_calculate(expression: str) -> float:
    if not isinstance(expression, str) or not expression.strip():
        raise ToolError("expression must be a non-empty string")
    e = expression.strip().replace(",", "").replace("$", "").replace("\u00d7", "*").replace("x", "*") \
        if re.fullmatch(r"[\d\s+\-*/().%xX\u00d7,$]+", expression.strip()) else expression.strip()
    e = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", r"(\1/100*\2)", e)
    if len(e) > 120:
        raise ToolError("expression too long (max 120 chars)")
    if not _CALC_OK.match(e):
        raise ToolError("only digits, + - * / % ** parentheses allowed")
    try:
        tree = ast.parse(e, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"invalid expression: {exc.msg}") from exc
    val = _ev(tree)
    return round(float(val), 6) if isinstance(val, float) else val


_WORD_OPS = [(r"multiplied by|times", "*"), (r"divided by|over", "/"), (r"plus", "+"), (r"minus", "-")]


def extract_expression(question: str) -> str | None:
    q = question.replace(",", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*\$?(\d+(?:\.\d+)?)", q)
    if m:
        return f"{m.group(1)}% of {m.group(2)}"
    for pat, sym in _WORD_OPS:
        q = re.sub(rf"(?<=\d)\s+(?:{pat})\s+(?=\$?\d)", f" {sym} ", q)
    q = re.sub(r"(?<=\d)\s*[x\u00d7]\s*(?=\$?\d)", " * ", q)
    m = re.search(r"\$?\d+(?:\.\d+)?(?:\s*[-+*/]\s*\(?\$?\d+(?:\.\d+)?\)?)+", q)
    return m.group(0).replace("$", "").strip() if m else None


# -------------------------------------------------------------------- csv lookup
def csv_lookup_impl(rows_by_file: dict[str, list[dict]], query: str, max_rows: int = 3) -> list[dict]:
    qs = set(content_stems(query))
    scored = []
    for fname, rows in rows_by_file.items():
        for i, r in enumerate(rows):
            rs = set(content_stems(" ".join(r.values())))
            if not qs or not rs:
                continue
            inter = qs & rs
            score = len(inter) / len(qs)
            if score >= 0.5:
                scored.append((score, fname, i + 2, r))  # +2: header is row 1
    scored.sort(key=lambda t: -t[0])
    return [{"file": f, "row": n, "match": round(s, 2), "record": r} for s, f, n, r in scored[:max_rows]]


# ------------------------------------------------------------------------ weather
ALLOWED_HOSTS = ("geocoding-api.open-meteo.com", "api.open-meteo.com")


def _http_get(url: str, params: dict, timeout: float = 5.0) -> dict:
    host = re.sub(r"^https?://", "", url).split("/")[0]
    if host not in ALLOWED_HOSTS:
        raise ToolError(f"host '{host}' is not allow-listed")
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


def weather_impl(city: str, http_get: Callable = _http_get) -> dict:
    if not isinstance(city, str) or not re.fullmatch(r"[A-Za-z][A-Za-z .'\-]{1,59}", city.strip()):
        raise ToolError("city must be 2-60 letters/spaces")
    geo = http_get("https://geocoding-api.open-meteo.com/v1/search", {"name": city.strip(), "count": 1})
    res = (geo or {}).get("results") or []
    if not res:
        raise ToolError(f"city '{city}' not found")
    g = res[0]
    wx = http_get("https://api.open-meteo.com/v1/forecast",
                  {"latitude": g["latitude"], "longitude": g["longitude"], "current_weather": "true"})
    cw = (wx or {}).get("current_weather")
    if not cw:
        raise ToolError("weather service returned no current_weather")
    return {"city": g.get("name", city), "country": g.get("country"), "temperature_c": cw.get("temperature"),
            "windspeed_kmh": cw.get("windspeed"), "weathercode": cw.get("weathercode"), "time": cw.get("time"),
            "source": "open-meteo.com"}


# --------------------------------------------------------------------- toolbox
class ToolBox:
    """Executes only whitelisted tools that the agent definition attached."""

    def __init__(self, attached: list[str], csv_rows: dict[str, list[dict]] | None = None,
                 http_get: Callable | None = None, timeout: float = 6.0):
        bad = [t for t in attached if t not in TOOL_WHITELIST]
        if bad:
            raise ToolError(f"tools not in whitelist: {bad}")
        self.attached = list(attached)
        self.csv_rows = csv_rows or {}
        self.http_get = http_get or _http_get
        self.timeout = timeout
        self.trace: list[dict] = []

    def call(self, name: str, args: dict) -> dict:
        t0 = time.time()
        rec = {"tool": name, "args": args, "ok": False, "result": None, "error": None}
        try:
            if name not in self.attached:
                raise ToolError(f"tool '{name}' is not attached to this agent")
            ex = ThreadPoolExecutor(max_workers=1)
            fut = ex.submit(self._run, name, args)
            try:
                rec["result"] = fut.result(timeout=self.timeout)
                rec["ok"] = True
            except FTimeout:
                raise ToolError(f"tool timed out after {self.timeout}s")
            finally:
                ex.shutdown(wait=False)
        except ToolError as exc:
            rec["error"] = str(exc)
        except Exception as exc:  # never leak a stack trace to the agent
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        rec["duration_ms"] = round((time.time() - t0) * 1000, 1)
        self.trace.append(rec)
        return rec

    def _run(self, name: str, args: dict):
        if name == "calculator":
            return {"expression": args.get("expression"), "value": safe_calculate(args.get("expression"))}
        if name == "current_date":
            d = dt.date.today()
            return {"date": d.isoformat(), "weekday": d.strftime("%A")}
        if name == "csv_lookup":
            q = args.get("query")
            mr = args.get("max_rows", 3)
            if not isinstance(q, str) or not q.strip() or len(q) > 200:
                raise ToolError("query must be a non-empty string (<=200 chars)")
            if not isinstance(mr, int) or not 1 <= mr <= 10:
                raise ToolError("max_rows must be an integer 1-10")
            return csv_lookup_impl(self.csv_rows, q, mr)
        if name == "weather":
            return weather_impl(args.get("city"), self.http_get)
        raise ToolError("unknown tool")


# ------------------------------------------------------------- tool selection
SIGNALS: dict[str, list[tuple[str, str]]] = {
    "csv_lookup": [(r"catalog|inventory|\bsku\b|part number|part no\b", "catalogue/inventory"),
                   (r"\bspares?\b|\bparts?\b|\bitems?\b|\bproducts?\b", "item/part nouns"),
                   (r"\bpric(e|es|ing)\b|\bcosts?\b", "price"),
                   (r"\bstock\b|availab", "availability"),
                   (r"lead[- ]?times?|\bdelivery\b", "lead time"),
                   (r"look ?up", "lookup")],
    "calculator": [(r"calculat|\bcompute", "calculate"),
                   (r"\btotal|\bsum\b|\bsubtotal", "totals"),
                   (r"\bcosts?\b|\bpric(e|es|ing)\b|\bbudget", "money"),
                   (r"percent|%|discount|\btax\b|\bvat\b", "percent/discount"),
                   (r"quantit|\bunits?\b", "quantities"),
                   (r"\bconvert", "convert")],
    "current_date": [(r"\btoday|todays|today's|current date|what day", "today"),
                     (r"deadline|\bdue\b|expir|overdue|days (until|left|remaining)", "deadline"),
                     (r"as of now|upcoming", "now")],
    "weather": [(r"weather|forecast|temperature|\brain|\bwind\b|sea state|swell|storm", "weather")],
}
MIN_SIGNALS = {"csv_lookup": 2, "calculator": 2, "current_date": 1, "weather": 1}


def select_tools(context_text: str, has_csv: bool) -> dict:
    """Context-based selection from brief + requirements + interview answers (never from
    the raw documents). A CSV file alone does NOT attach csv_lookup."""
    text = context_text.lower()
    attached, excluded = [], []
    for name in TOOL_WHITELIST:
        hits = [label for pat, label in SIGNALS[name] if re.search(pat, text)]
        need = MIN_SIGNALS[name]
        if name == "csv_lookup" and not has_csv:
            excluded.append({"name": name, "reason": "no CSV file in the knowledge folder"})
        elif "calculator" == name and "calculat" in " ".join(hits) or len(hits) >= need:
            attached.append({"name": name, "reason": f"brief/requirements signal: {', '.join(hits)}", "signals": hits})
        else:
            why = (f"only {len(hits)} of {need} required signals ({', '.join(hits) or 'none'})"
                   + ("; a CSV is present but the brief does not call for row-level lookups" if name == "csv_lookup" and has_csv else ""))
            excluded.append({"name": name, "reason": why})
    return {"attached": attached, "excluded": excluded}
