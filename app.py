"""ForgeAI Control Room - Streamlit dashboard. Every number shown comes from a real run's artifacts;
there are no placeholder scores or fake progress bars."""
from __future__ import annotations

import difflib
import json
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from forgeai.documents import load_folder
from forgeai.factory import run_factory
from forgeai.groundability import analyze
from forgeai.documents import chunk_documents
from forgeai.generator import derive_chunking
from forgeai.interviewer import build_questions
from forgeai.llm import DEFAULT_MODEL, get_llm
from forgeai.retrieval import Retriever
from forgeai.runner import Agent
from forgeai.cli import DEMOS

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="ForgeAI Control Room", page_icon="🛠️", layout="wide")

st.markdown("""
<style>
.block-container{padding-top:1.4rem;max-width:1250px}
h1,h2,h3{letter-spacing:-.01em}
.hero{background:linear-gradient(120deg,#0f2a4a 0%,#10213d 55%,#1b1b3a 100%);border:1px solid #23406a;border-radius:16px;padding:20px 26px;margin-bottom:14px}
.hero h1{margin:0;font-size:1.9rem}.hero p{margin:.2rem 0 0;color:#9fb3d1}
.card{background:#111a2e;border:1px solid #223253;border-radius:12px;padding:14px 16px;margin-bottom:10px}
.pill{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.78rem;margin:2px 4px 2px 0;border:1px solid #2d4a7a;background:#14284a;color:#cfe3ff}
.ok{border-color:#1f7a52;background:#0f2e22;color:#b6f2d2}.warn{border-color:#8a6d1c;background:#33290d;color:#ffe9a8}.bad{border-color:#8a2c2c;background:#3a1414;color:#ffc9c9}
.stage{padding:6px 10px;border-left:3px solid #2d4a7a;margin:4px 0;background:#0f182b;border-radius:0 8px 8px 0;font-size:.92rem}
.src{font-size:.8rem;color:#8fa6c8}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🛠️ ForgeAI Control Room</h1><p>The agent that builds agents: interview → groundability guard → generate → '
            'auto-evaluate → critic-optimize (max 3) → honest report.</p></div>', unsafe_allow_html=True)

ss = st.session_state
for k, v in {"result": None, "out_dir": None, "questions": None, "ground": None, "docs_dir": None, "chat": [], "stages": []}.items():
    ss.setdefault(k, v)


def pill(text, kind=""):
    return f'<span class="pill {kind}">{text}</span>'


def load_run(out: Path):
    ss.out_dir = out
    ss.chat = []
    ss.pop("agent", None)


def J(name):
    p = Path(ss.out_dir) / name
    return json.loads(p.read_text()) if p.exists() else None


# ----------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    use_llm = st.toggle("Use local LLM (Ollama)", value=True)
    model = st.text_input("Model", DEFAULT_MODEL)
    llm, msg = get_llm(model, use_llm)
    st.markdown(pill("LLM ACTIVE", "ok") if llm else pill("DETERMINISTIC FALLBACK", "warn"), unsafe_allow_html=True)
    st.caption(msg)
    st.caption("Max 5 interview questions · max 3 repair iterations · tools whitelisted.")
    st.divider()
    st.subheader("Open a previous run")
    runs = sorted([p.parent for p in (ROOT / "outputs").glob("*/REPORT.md")])
    pick = st.selectbox("Committed / earlier runs", ["-"] + [p.name for p in runs])
    if pick != "-" and st.button("Load run"):
        load_run(ROOT / "outputs" / pick)
        st.rerun()

tabs = st.tabs(["① Build", "② Requirements & Groundability", "③ Agent", "④ Scores", "⑤ Failures & Changes",
                "⑥ Evidence passport", "⑦ Chat", "⑧ Download"])

# ---------------------------------------------------------------------------- build
with tabs[0]:
    c1, c2 = st.columns([3, 2])
    with c1:
        demo = st.selectbox("Start from a demo (optional)", ["-"] + list(DEMOS))
        default_brief = DEMOS[demo][1] if demo != "-" else ""
        brief = st.text_area("One-paragraph brief", value=default_brief, height=110, key=f"brief_{demo}",
                             placeholder="I need an assistant that answers HR policy questions for shore staff.")
    with c2:
        files = st.file_uploader("Documents (PDF / MD / TXT / CSV)", accept_multiple_files=True, type=["pdf", "md", "txt", "csv"])
        st.caption("Or use the demo folder if one is selected.")
    if st.button("1 · Inspect documents & interview", type="primary", disabled=not brief.strip()):
        tmp = Path(tempfile.mkdtemp(prefix="forgeai_docs_"))
        if files:
            for f in files:
                (tmp / f.name).write_bytes(f.getvalue())
            ss.docs_dir = tmp
        elif demo != "-":
            ss.docs_dir = ROOT / "demos" / DEMOS[demo][0] / "docs"
        else:
            st.error("Upload documents or pick a demo.")
            st.stop()
        docs, warns = load_folder(ss.docs_dir)
        if not docs:
            st.error(f"No usable documents. {warns}")
            st.stop()
        qs, draft, by = build_questions(brief, docs, llm)
        ch = chunk_documents(docs, derive_chunking(docs).size_words, derive_chunking(docs).overlap_words)
        ss.ground = analyze(brief, Retriever(ch, extra_texts=[d.title for d in docs] + [h for d in docs for h in d.headings]), llm)
        ss.questions, ss.docs_warn, ss.ndocs = qs, warns, len(docs)
    if ss.questions:
        g = ss.ground
        kind = {"ok": "ok", "warn": "warn", "blocked": "bad"}[g.verdict]
        st.markdown(f"**Groundability:** {pill(g.verdict.upper(), kind)} supported fraction {g.supported_fraction}", unsafe_allow_html=True)
        if g.verdict != "ok":
            (st.error if g.verdict == "blocked" else st.warning)(g.limitation_statement)
        for t in ss.docs_warn:
            st.caption(f"⚠️ {t}")
        st.subheader(f"Interview ({len(ss.questions)} of max 5 questions)")
        answers = {}
        for q in ss.questions:
            answers[q.key] = st.text_input(q.text, value=q.default, key=f"q_{q.key}")
        override = st.checkbox("Override a 'blocked' verdict (not recommended)", value=False) if g.verdict == "blocked" else False
        if st.button("2 · Build, evaluate & optimise", type="primary", disabled=(g.verdict == "blocked" and not override)):
            out = ROOT / "outputs" / f"ui_{time.strftime('%Y%m%d_%H%M%S')}"
            ss.stages = []
            box = st.container()

            def on_stage(name, status, info):
                icon = {"running": "⏳", "done": "✅", "blocked": "⛔"}.get(status, "•")
                ss.stages.append((name, status, info))
                if status != "running":
                    box.markdown(f'<div class="stage">{icon} <b>{name}</b> — {json.dumps({k: v for k, v in info.items() if k in ("documents","chunks","questions","verdict","tools","excluded","n_cases","decision","changes")}, default=str)}</div>', unsafe_allow_html=True)

            with st.spinner("Running the factory (stages appear as they truly complete)…"):
                ss.result = run_factory(brief, ss.docs_dir, out, unattended=False, answers=answers, ask=None,
                                        model=model, use_llm=use_llm, force=override, on_stage=on_stage)
            load_run(out)
            st.success("Done. Explore the other tabs." if ss.result.status == "ok" else "Blocked by the groundability guard.")
    if ss.out_dir:
        st.caption(f"Active run: `{Path(ss.out_dir).name}`")

# --------------------------------------------------------------- requirements
with tabs[1]:
    if not ss.out_dir:
        st.info("Build or load a run first.")
    else:
        req, g = J("requirements.json"), J("groundability_report.json")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Requirements document")
            st.json({k: req[k] for k in ("scope", "audience", "tone", "must_answer", "must_refuse", "unattended", "drafted_by")})
            st.subheader("Interview transcript")
            for t in req["interview"]:
                st.markdown(f'<div class="card"><b>{t["question"]}</b><br>↳ {t["answer"]}<br>{pill(t["source"])}</div>', unsafe_allow_html=True)
        with c2:
            st.subheader("Groundability guard")
            kind = {"ok": "ok", "warn": "warn", "blocked": "bad"}[g["verdict"]]
            st.markdown(pill(g["verdict"].upper(), kind), unsafe_allow_html=True)
            st.caption(g["method"])
            st.dataframe(pd.DataFrame(g["topics"])[["topic", "status", "term_support", "best_retrieval_score"]], hide_index=True, width="stretch")
            st.write(g["limitation_statement"])

# ------------------------------------------------------------------------ agent
with tabs[2]:
    if not ss.out_dir or not (Path(ss.out_dir) / "agent_package/agent.json").exists():
        st.info("No generated agent in this run.")
    else:
        d = J("agent_package/agent.json")
        c1, c2 = st.columns([2, 1])
        with c1:
            st.subheader("Agent definition (final)")
            st.json(d, expanded=1)
        with c2:
            st.subheader("Tools")
            if d["tools"]:
                for t in d["tools"]:
                    st.markdown(f'<div class="card">{pill(t["name"], "ok")}<br><span class="src">{t["reason"]}</span></div>', unsafe_allow_html=True)
            else:
                st.markdown(pill("no tools attached", "warn"), unsafe_allow_html=True)
            for t in d["tool_selection_excluded"]:
                st.markdown(f'<div class="card">{pill(t["name"] + " excluded", "bad")}<br><span class="src">{t["reason"]}</span></div>', unsafe_allow_html=True)
            st.caption(f"Generation mode: {d['generation_mode']}")

# ----------------------------------------------------------------------- scores
with tabs[3]:
    log = J("iteration_log.json") if ss.out_dir else None
    if not ss.out_dir or J("final_scorecard.json") is None:
        st.info("No scorecards yet.")
    else:
        rows = []
        base = json.loads(next((Path(ss.out_dir) / "iterations").glob("0_*/scorecard.json")).read_text())
        rows.append({"run": "0 baseline", **{k: base[k]["pass_rate"] for k in ("overall", "dev", "heldout")}, "decision": "-"})
        for rec in log:
            if "score_after" in rec:
                sa = rec["score_after"]
                rows.append({"run": f"{rec['iteration']}" + (" (reverted)" if rec["decision"] == "reverted" else ""),
                             **{k: sa[k]["pass_rate"] for k in ("overall", "dev", "heldout")}, "decision": rec["decision"]})
        df = pd.DataFrame(rows)
        st.subheader("Pass rate per iteration (real data)")
        st.line_chart(df.set_index("run")[["overall", "dev", "heldout"]], height=300)
        st.dataframe(df, hide_index=True, width="stretch")
        fs = J("final_scorecard.json")
        st.subheader("Final scorecard by category")
        st.dataframe(pd.DataFrame([{"category": k, **v} for k, v in fs["by_category"].items()]), hide_index=True, width="stretch")
        st.json(fs["metrics"])
        st.warning("Synthetic eval derived from the same documents: treat pass rates as optimistic; generalisation is unknown. "
                   "Dev = used by the critic, held-out = never used to pick fixes.")

# --------------------------------------------------------------------- failures
with tabs[4]:
    if not ss.out_dir or J("failures_final.json") is None:
        st.info("Nothing to show yet.")
    else:
        fails = J("failures_final.json")
        st.subheader("Remaining failures (final agent)")
        if not fails:
            st.success("No case fails — which on a synthetic set is a smoke-test pass, not proof of quality.")
        else:
            st.dataframe(pd.DataFrame(fails)[["case_id", "category", "category_of_case", "split", "question", "reason"]], hide_index=True, width="stretch")
        allf = []
        for p in sorted((Path(ss.out_dir) / "iterations").glob("*/results.json")):
            for r in json.loads(p.read_text()):
                if not r["passed"]:
                    allf.append({"run": p.parent.name, "case": r["id"], "category": r["category"]})
        st.subheader("Failure taxonomy per run")
        log = J("iteration_log.json") or []
        tax = [{"iteration": r["iteration"], **{c: sum(1 for f in r["failures_before"] if f["category"] == c) for c in ("retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal")}} for r in log]
        if tax:
            st.bar_chart(pd.DataFrame(tax).set_index("iteration"))
        st.subheader("Change log")
        for rec in log:
            st.markdown(f"**Iteration {rec['iteration']}** — {pill(rec.get('decision', 'n/a'))} {rec.get('stop_reason', '') or ''}", unsafe_allow_html=True)
            if rec["changes"]:
                st.dataframe(pd.DataFrame(rec["changes"])[["field", "before", "after", "category", "rationale", "targets", "targets_resolved"]].astype(str), hide_index=True, width="stretch")
        defs = sorted((Path(ss.out_dir) / "agent_definitions").glob("*.json"))
        if len(defs) >= 2:
            a, b = json.dumps(json.loads(defs[0].read_text()), indent=1).splitlines(), json.dumps(J("agent_package/agent.json"), indent=1).splitlines()
            st.subheader("Definition diff: baseline → final")
            st.code("\n".join(difflib.unified_diff(a, b, "baseline", "final", lineterm="", n=1)) or "(no change)", language="diff")

# --------------------------------------------------------------------- passport
with tabs[5]:
    if not ss.out_dir or J("evidence_passport.json") is None:
        st.info("No passport yet.")
    else:
        st.json(J("evidence_passport.json"))
        ev = J("eval_set.json")
        st.subheader("Eval case provenance (first 5)")
        st.json(ev[:5], expanded=False)
        st.markdown((Path(ss.out_dir) / "REPORT.md").read_text())

# -------------------------------------------------------------------------- chat
with tabs[6]:
    pkg = Path(ss.out_dir) / "agent_package" if ss.out_dir else None
    if not pkg or not (pkg / "agent.json").exists():
        st.info("Build or load a run to chat with its agent.")
    else:
        if "agent" not in ss:
            ss.agent = Agent.from_package(pkg, llm=llm)
        ag = ss.agent
        st.caption(f"Chatting with **{ag.d.name}** · tools: {ag.d.tool_names or 'none'} · composition: {'LLM' if ag.llm else 'extractive (no LLM)'}")
        for m in ss.chat:
            with st.chat_message(m["role"]):
                st.write(m["text"])
                if m.get("meta"):
                    st.markdown(m["meta"], unsafe_allow_html=True)
        if q := st.chat_input("Ask the generated agent…"):
            r = ag.ask(q)
            ss.chat.append({"role": "user", "text": q})
            meta = ""
            if r.refused:
                meta = pill(f"refused · {r.refusal_reason}", "bad") + pill(f"coverage {r.coverage}") + pill(f"top score {r.top_score}")
            for c in r.citations:
                meta += pill(f"📄 {c['source']} p.{c['page']}", "ok")
            for t in r.tool_trace:
                meta += pill(f"🔧 {t['tool']} {'ok' if t['ok'] else 'err'}")
            ss.chat.append({"role": "assistant", "text": r.answer, "meta": meta})
            st.rerun()

# ---------------------------------------------------------------------- download
with tabs[7]:
    if not ss.out_dir:
        st.info("Nothing to download yet.")
    else:
        o = Path(ss.out_dir)
        for label, f, mime in [("Agent package (.zip: agent.json + knowledge)", "agent_package.zip", "application/zip"),
                               ("Report (REPORT.md)", "REPORT.md", "text/markdown"),
                               ("Agent definition (agent.json)", "agent_package/agent.json", "application/json"),
                               ("Evaluation set (eval_set.json)", "eval_set.json", "application/json")]:
            if (o / f).exists():
                st.download_button(label, (o / f).read_bytes(), file_name=Path(f).name, mime=mime)
        st.code("python -m forgeai chat --agent <unzipped folder>", language="bash")
