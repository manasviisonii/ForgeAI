"""Document ingestion (PDF / MD / TXT / CSV), nested folders, robust to bad files, and
overlap chunking with document + page provenance."""
from __future__ import annotations

import csv
import hashlib
import io
import re
import warnings as _w
from dataclasses import dataclass, field
from pathlib import Path

from .textutil import humanize, split_sentences

SUPPORTED = {".pdf", ".md", ".txt", ".csv"}


@dataclass
class Document:
    name: str                       # path relative to the folder (the citation id)
    kind: str                       # pdf|md|txt|csv
    pages: list[tuple[int, str]]    # (page_no, text) ; for csv: (row_no, row text)
    sha256: str
    headings: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)

    @property
    def title(self) -> str:
        return humanize(self.name)

    @property
    def n_words(self) -> int:
        return sum(len(t.split()) for _, t in self.pages)


@dataclass
class Chunk:
    id: str
    doc: str
    page: int
    text: str
    heading: str = ""
    kind: str = "text"

    @property
    def index_text(self) -> str:
        return f"{self.heading}. {self.text}" if self.heading else self.text


def _paragraphs(text: str) -> list[tuple[bool, str]]:
    """Return [(is_heading, text)]. Bullets become their own paragraph."""
    out: list[tuple[bool, str]] = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        lines = [l.rstrip() for l in block.split("\n") if l.strip()]
        if not lines:
            continue
        buf: list[str] = []

        def flush():
            if buf:
                para = " ".join(buf).strip()
                words = para.split()
                is_h = len(lines) == 1 and len(words) <= 9 and not para.endswith((".", ",", ";"))
                out.append((is_h, para.lstrip("# ").strip() if para.startswith("#") else para))
                buf.clear()

        for li, ln in enumerate(lines):
            st = ln.strip()
            nxt = lines[li + 1].strip() if li + 1 < len(lines) else ""
            if (not st.startswith("#") and nxt and len(st.split()) <= 9 and st[0].isupper()
                    and not st.endswith((".", ",", ";", "?", "!")) and not re.match(r"^([-*\u2022]|\d+[.)])\s", st)
                    and (len(nxt.split()) > 6 or nxt.endswith("."))):
                flush()
                out.append((True, st))
            elif st.startswith("#"):
                flush()
                out.append((True, st.lstrip("# ").strip()))
            elif re.match(r"^([-*\u2022]|\d+[.)])\s+", st):
                flush()
                out.append((False, re.sub(r"^([-*\u2022]|\d+[.)])\s+", "", st)))
            else:
                buf.append(st)
        flush()
    return out


def _read_pdf(path: Path) -> tuple[list[tuple[int, str]], list[str]]:
    import pymupdf  # noqa: PLC0415

    warns: list[str] = []
    pages: list[tuple[int, str]] = []
    with pymupdf.open(path) as pdf:
        for i, page in enumerate(pdf, start=1):
            blocks = page.get_text("blocks")
            texts = [re.sub(r"\s*\n\s*", " ", b[4]).strip() for b in blocks if len(b) > 4 and b[4].strip()]
            text = "\n\n".join(texts)
            if len(text.strip()) < 20:
                warns.append(f"{path.name} page {i}: no extractable text (scanned image? OCR is not supported)")
                continue
            pages.append((i, text))
    return pages, warns


def load_folder(folder: str | Path) -> tuple[list[Document], list[str]]:
    folder = Path(folder)
    docs: list[Document] = []
    warns: list[str] = []
    if not folder.is_dir():
        raise FileNotFoundError(f"Document folder not found: {folder}")
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        if p.suffix.lower() not in SUPPORTED:
            warns.append(f"{p.relative_to(folder)}: unsupported type '{p.suffix}', skipped")
            continue
        rel = p.relative_to(folder).as_posix()
        try:
            raw = p.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            ext = p.suffix.lower()
            if ext == ".pdf":
                with _w.catch_warnings():
                    _w.simplefilter("ignore")
                    pages, pw = _read_pdf(p)
                warns += pw
                kind, rows, cols = "pdf", [], []
            elif ext == ".csv":
                txt = raw.decode("utf-8-sig", errors="replace")
                reader = csv.DictReader(io.StringIO(txt))
                rows = [
                    {k.strip(): (v or "").strip() for k, v in r.items() if k}
                    for r in reader
                ]
                cols = [c.strip() for c in (reader.fieldnames or [])]
                pages = [
                    (i, "; ".join(f"{k}: {v}" for k, v in r.items() if v != ""))
                    for i, r in enumerate(rows, start=2)  # row 1 is the header
                ]
                kind = "csv"
            else:
                txt = raw.decode("utf-8", errors="replace")
                pages = [(1, txt)] if txt.strip() else []
                kind, rows, cols = ext[1:], [], []
            if not pages:
                warns.append(f"{rel}: contains no usable text, skipped")
                continue
            heads: list[str] = []
            if kind != "csv":
                for _, t in pages:
                    heads += [h for is_h, h in _paragraphs(t) if is_h]
            docs.append(Document(rel, kind, pages, sha, heads, cols, rows))
        except Exception as exc:  # corrupt / unreadable file must not kill the run
            warns.append(f"{rel}: could not be parsed ({type(exc).__name__}: {exc}), skipped")
    return docs, warns


def chunk_documents(docs: list[Document], size: int = 120, overlap: int = 24) -> list[Chunk]:
    """Sentence-aware windows of ~`size` words with ~`overlap` words carried over.
    Chunks never cross a page boundary so that page provenance stays exact.
    CSV rows are one chunk each (the row is the atomic unit of evidence)."""
    chunks: list[Chunk] = []
    for d in docs:
        if d.kind == "csv":
            for rowno, text in d.pages:
                chunks.append(Chunk(f"{d.name}#row{rowno}", d.name, rowno, f"{d.title}: {text}", kind="row"))
            continue
        for page_no, text in d.pages:
            heading = ""
            cur: list[str] = []
            cur_w = 0
            n = 0

            def emit():
                nonlocal cur, cur_w, n
                if not cur:
                    return
                n += 1
                chunks.append(Chunk(f"{d.name}#p{page_no}-{n}", d.name, page_no, "\n".join(cur), heading))
                # carry overlap (last sentences up to `overlap` words)
                carry: list[str] = []
                w = 0
                for s in reversed(cur):
                    sw = len(s.split())
                    if w + sw > overlap:
                        break
                    carry.insert(0, s)
                    w += sw
                cur, cur_w = carry, w

            for is_h, para in _paragraphs(text):
                if is_h:
                    emit()
                    cur, cur_w = [], 0
                    heading = para
                    continue
                for s in split_sentences(para):
                    sw = len(s.split())
                    if cur_w + sw > size and cur_w > overlap:
                        emit()
                    cur.append(s)
                    cur_w += sw
            # final flush: only if something new beyond pure overlap
            if cur:
                n += 1
                chunks.append(Chunk(f"{d.name}#p{page_no}-{n}", d.name, page_no, "\n".join(cur), heading))
    # de-duplicate chunks that are pure overlap copies of the previous one
    uniq: list[Chunk] = []
    for c in chunks:
        if uniq and uniq[-1].doc == c.doc and uniq[-1].page == c.page and c.text in uniq[-1].text:
            continue
        uniq.append(c)
    return uniq
