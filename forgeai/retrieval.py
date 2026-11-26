"""Hybrid lexical retrieval (word TF-IDF with stems+bigrams, char n-gram TF-IDF) with an
optional dense-embedding blend when `sentence-transformers` is installed. Also exposes an
IDF-weighted *coverage* signal used by the groundability gate."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .documents import Chunk
from .textutil import content_stems


def _analyzer(text: str) -> list[str]:
    toks = content_stems(text, drop=set())
    return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]


class Retriever:
    def __init__(self, chunks: list[Chunk], use_embeddings: bool = False, extra_texts: list[str] | None = None):
        self.chunks = chunks
        self.backend = "tfidf_word_char"
        texts = [c.index_text for c in chunks] or ["empty"]
        self.word = TfidfVectorizer(analyzer=_analyzer, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.W = self.word.fit_transform(texts)
        self.C = self.char.fit_transform(texts)
        self.embedder = None
        self.E = None
        self.embedding_note = None
        if use_embeddings:
            try:  # optional dependency; NOT exercised in the offline test-suite
                from sentence_transformers import SentenceTransformer  # noqa: PLC0415

                self.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                self.E = self.embedder.encode(texts, normalize_embeddings=True)
                self.backend = "hybrid_tfidf_embedding"
            except Exception as exc:
                self.embedding_note = f"embeddings unavailable ({type(exc).__name__}); using TF-IDF only"
        # document frequency over *unigram stems* for IDF-weighted coverage
        self.n = max(len(chunks), 1)
        df: Counter = Counter()
        self.chunk_stems: list[set[str]] = []
        for c in chunks:
            s = set(content_stems(c.index_text, drop=set()))
            self.chunk_stems.append(s)
            df.update(s)
        self.heading_vocab: set[str] = set()
        for t in extra_texts or []:       # titles / headings with no body text under them
            for st in set(content_stems(t, drop=set())):
                df[st] += 1
                self.heading_vocab.add(st)
        self.df = df
        self.vocab = set(df)

    def idf(self, stem: str) -> float:
        return math.log((self.n + 1) / (self.df.get(stem, 0) + 1)) + 1.0

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        sw = (self.W @ self.word.transform([query]).T).toarray().ravel()
        sc = (self.C @ self.char.transform([query]).T).toarray().ravel()
        score = 0.7 * sw + 0.3 * sc
        if self.E is not None:
            qe = self.embedder.encode([query], normalize_embeddings=True)[0]
            score = 0.6 * score + 0.4 * np.clip(self.E @ qe, 0, 1)
        idx = np.argsort(-score)[:k]
        return [(self.chunks[i], float(score[i])) for i in idx if score[i] > 0]

    def coverage(self, query: str, hits: list[tuple[Chunk, float]]) -> float:
        """Fraction of the query's IDF mass whose terms occur in the retrieved text.
        Terms absent from the whole corpus get the maximum IDF, so an out-of-scope question
        built from unseen vocabulary scores near 0 even if it shares generic words."""
        q = set(content_stems(query))
        if not q:
            return 0.0
        covered_terms: set[str] = set()
        for c, _ in hits:
            covered_terms |= set(content_stems(c.index_text, drop=set()))
        tot = sum(self.idf(t) for t in q)
        got = sum(self.idf(t) for t in q if t in covered_terms)
        return got / tot if tot else 0.0

    def term_support(self, phrase: str) -> tuple[float, float]:
        """(idf-weighted fraction of phrase stems present in corpus - synonym-aware, operation words
        ignored - and best retrieval score of the phrase)."""
        from .textutil import EQUIV, OPERATION_WORDS  # noqa: PLC0415

        q = {t for t in content_stems(phrase) if t not in OPERATION_WORDS}
        if not q:
            return 1.0, 0.0
        def present(t):
            return t in self.vocab or any(e in self.vocab for e in EQUIV.get(t, ()))
        tot = sum(self.idf(t) for t in q)
        got = sum(self.idf(t) for t in q if present(t))
        hits = self.search(phrase, 1)
        best = hits[0][1] if hits else 0.0
        if q <= self.heading_vocab:        # the topic IS a document title/heading
            best = max(best, 0.1)
        return got / tot, best
