"""ForgeAI command line.
  python -m forgeai doctor
  python -m forgeai build  --brief "..." --docs FOLDER --out outputs/NAME [--unattended] [--no-llm] [--model qwen2.5:3b]
  python -m forgeai chat   --agent outputs/NAME/agent_package
  python -m forgeai demo   hr|procurement|all
  python -m forgeai hidden --brief "..." --docs FOLDER          (one command for an unseen brief + folder)"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from .factory import run_factory
from .llm import DEFAULT_MODEL, get_llm
from .runner import Agent

ROOT = Path(__file__).resolve().parent.parent
DEMOS = {
    "hr": ("hr_policy", "I need an assistant that answers HR policy questions for shore staff."),
    "procurement": ("maritime_procurement",
                    "An assistant that answers questions about spare part availability, pricing, supplier terms and lead times "
                    "for vessel crews, and can total order costs."),
}


def _printer(name, status, info):
    if status == "running":
        print(f"[ForgeAI] {name} ...", flush=True)
    else:
        brief = {k: v for k, v in info.items() if k in ("documents", "chunks", "questions", "verdict", "unsupported", "tools",
                                                         "excluded", "n_cases", "decision", "changes")}
        print(f"[ForgeAI] {name}: {status} {brief if brief else ''}", flush=True)


def _summary(res):
    print("\n" + "=" * 70)
    if res.status == "blocked":
        print("BLOCKED by groundability guard:", res.groundability["limitation_statement"])
        print("See", res.out_dir / "BLOCKED.md")
        return
    for k, v in res.modes.items():
        print(f"  {k}: {v}")
    s0, sf = res.scorecards[0]["overall"], res.final_scorecard["overall"]
    print(f"\nBaseline {s0['passed']}/{s0['total']} -> Final {sf['passed']}/{sf['total']} "
          f"(dev {res.final_scorecard['dev']['pass_rate']}, held-out {res.final_scorecard['heldout']['pass_rate']})")
    print("Tools attached:", [t["name"] for t in res.definition["tools"]] or "none")
    print("Report:", res.report_path)
    print("Agent package:", res.package_dir, "| zip:", res.zip_path)
    print(f"Chat with it:  python -m forgeai chat --agent {res.package_dir}")


def chat(agent_path: str, use_llm: bool = True, model: str | None = None):
    llm, msg = get_llm(model, use_llm)
    agent = Agent.from_package(agent_path, llm=llm)
    print(f"Loaded '{agent.d.name}' | tools: {agent.d.tool_names or 'none'} | {msg}\nType a question (blank line to quit).")
    while True:
        try:
            q = input("\nyou> ").strip()
        except EOFError:
            break
        if not q:
            break
        r = agent.ask(q)
        print(f"agent> {r.answer}")
        if r.refused:
            print(f"  [refused: {r.refusal_reason}; coverage={r.coverage}, top_score={r.top_score}]")
        for c in r.citations:
            print(f"  [source] {c['source']} p.{c['page']}")
        for t in r.tool_trace:
            print(f"  [tool] {t['tool']} {t['args']} ok={t['ok']}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="forgeai")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor")
    for name in ("build", "hidden"):
        b = sub.add_parser(name)
        b.add_argument("--brief", required=True)
        b.add_argument("--docs", required=True)
        b.add_argument("--out")
        b.add_argument("--unattended", action="store_true")
        b.add_argument("--no-llm", action="store_true")
        b.add_argument("--model", default=None)
        b.add_argument("--judge-model", default=None)
        b.add_argument("--force", action="store_true")
        b.add_argument("--max-iters", type=int, default=3)
    c = sub.add_parser("chat")
    c.add_argument("--agent", required=True)
    c.add_argument("--no-llm", action="store_true")
    c.add_argument("--model", default=None)
    d = sub.add_parser("demo")
    d.add_argument("which", choices=["hr", "procurement", "all"])
    d.add_argument("--no-llm", action="store_true")
    d.add_argument("--model", default=None)
    a = ap.parse_args(argv)

    if a.cmd == "doctor":
        llm, msg = get_llm(DEFAULT_MODEL, True)
        print("Python:", sys.version.split()[0])
        print("LLM:", msg)
        for mod in ("sklearn", "pymupdf", "pydantic", "streamlit", "sentence_transformers"):
            try:
                __import__(mod)
                print(f"  {mod}: installed")
            except Exception:
                print(f"  {mod}: MISSING" + (" (optional)" if mod == "sentence_transformers" else ""))
        return 0
    if a.cmd == "chat":
        chat(a.agent, not a.no_llm, a.model)
        return 0
    if a.cmd == "demo":
        for key in (["hr", "procurement"] if a.which == "all" else [a.which]):
            folder, brief = DEMOS[key]
            res = run_factory(brief, ROOT / "demos" / folder / "docs", ROOT / "outputs" / folder, unattended=True,
                              model=a.model, use_llm=not a.no_llm, on_stage=_printer,
                              command=f"python -m forgeai demo {key}")
            _summary(res)
        return 0
    out = a.out or (ROOT / "outputs" / f"hidden_{dt.datetime.now():%Y%m%d_%H%M%S}")
    res = run_factory(a.brief, a.docs, out, unattended=a.unattended or a.cmd == "hidden", model=a.model,
                      use_llm=not a.no_llm, judge_model=a.judge_model, max_iters=a.max_iters, force=a.force,
                      on_stage=_printer)
    _summary(res)
    return 0 if res.status == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())
