"""Hybrid BM25 + TF-IDF Cosine retriever with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .chunker import Chunk
from .normalizer import tokenize


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    rrf_score: float
    bm25_score: float
    cosine_score: float
    matched_terms: tuple[str, ...]


class HybridRetriever:
    """In-memory hybrid bilingual retriever requiring zero external vector DB."""

    def __init__(self, chunks: list[Chunk], *, k1: float = 1.5, b: float = 0.75, rrf_k: int = 60) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k

        self._tokens: list[list[str]] = [tokenize(c.text) for c in chunks]
        self._tfs: list[Counter[str]] = [Counter(ts) for ts in self._tokens]
        self._doc_lens: list[int] = [len(ts) for ts in self._tokens]
        self._avg_len: float = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 1.0

        self._df: Counter[str] = Counter()
        for tf in self._tfs:
            for term in tf:
                self._df[term] += 1

        n = max(len(chunks), 1)
        self._idf_bm25: dict[str, float] = {
            t: math.log(1.0 + (n - df + 0.5) / (df + 0.5)) for t, df in self._df.items()
        }
        self._idf_tfidf: dict[str, float] = {
            t: math.log((n + 1.0) / (df + 1.0)) + 1.0 for t, df in self._df.items()
        }
        self._tfidf_norms: list[float] = [
            math.sqrt(sum((cnt * self._idf_tfidf.get(t, 1.0)) ** 2 for t, cnt in tf.items())) or 1.0
            for tf in self._tfs
        ]

    def search(self, query: str, *, top_k: int = 4) -> list[SearchResult]:
        if not self.chunks:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        q_tf = Counter(q_tokens)

        bm25_scores: list[float] = []
        cos_scores: list[float] = []
        matched: list[tuple[str, ...]] = []

        q_norm = math.sqrt(sum((cnt * self._idf_tfidf.get(t, 1.0)) ** 2 for t, cnt in q_tf.items())) or 1.0

        for idx, tf in enumerate(self._tfs):
            dl = self._doc_lens[idx]
            bm25 = 0.0
            dot = 0.0
            hits: list[str] = []
            for term, q_cnt in q_tf.items():
                f = tf.get(term, 0)
                if f <= 0:
                    continue
                hits.append(term)
                idf = self._idf_bm25.get(term, 0.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / max(self._avg_len, 1.0)))
                bm25 += idf * ((f * (self.k1 + 1.0)) / denom)
                idf_t = self._idf_tfidf.get(term, 1.0)
                dot += (f * idf_t) * (q_cnt * idf_t)

            bm25_scores.append(bm25)
            cos_scores.append(dot / (self._tfidf_norms[idx] * q_norm))
            matched.append(tuple(hits))

        # Reciprocal Rank Fusion over BM25 rank + Cosine rank
        bm25_order = sorted(range(len(self.chunks)), key=lambda i: bm25_scores[i], reverse=True)
        cos_order = sorted(range(len(self.chunks)), key=lambda i: cos_scores[i], reverse=True)
        bm25_rank = {idx: r for r, idx in enumerate(bm25_order, start=1)}
        cos_rank = {idx: r for r, idx in enumerate(cos_order, start=1)}

        candidates: list[SearchResult] = []
        for idx, chunk in enumerate(self.chunks):
            if bm25_scores[idx] <= 0 and cos_scores[idx] <= 0:
                continue
            rrf = (1.0 / (self.rrf_k + bm25_rank[idx])) + (1.0 / (self.rrf_k + cos_rank[idx]))
            candidates.append(
                SearchResult(
                    chunk=chunk,
                    rrf_score=round(rrf, 5),
                    bm25_score=round(bm25_scores[idx], 4),
                    cosine_score=round(cos_scores[idx], 4),
                    matched_terms=matched[idx],
                )
            )

        candidates.sort(key=lambda r: r.rrf_score, reverse=True)
        return candidates[:top_k]
