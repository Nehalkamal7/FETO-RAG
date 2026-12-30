"""Sentence-aware bilingual (Arabic/English) chunker with overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .normalizer import estimate_tokens

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?؟۔\n])\s+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    start_char: int
    end_char: int
    est_tokens: int


def chunk_text(
    text: str,
    doc_id: str = "doc",
    *,
    chunk_size: int = 380,
    overlap: int = 80,
) -> list[Chunk]:
    """Split bilingual text along sentence boundaries with safe overlap.

    Guards against overlap >= chunk_size to prevent infinite loops.
    """
    cleaned = text.strip()
    if not cleaned:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    safe_overlap = max(0, min(overlap, chunk_size - 1))

    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(cleaned) if s.strip()]
    if not sentences:
        return []

    chunks: list[Chunk] = []
    cur: list[str] = []
    cur_len = 0
    cursor = 0
    idx = 0

    for sent in sentences:
        sent_len = len(sent)
        if cur and cur_len + sent_len + 1 > chunk_size:
            body = " ".join(cur)
            idx += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}#C{idx:02d}",
                    doc_id=doc_id,
                    text=body,
                    start_char=cursor,
                    end_char=cursor + len(body),
                    est_tokens=estimate_tokens(body),
                )
            )
            # Carry trailing sentences up to safe_overlap
            carry: list[str] = []
            carry_len = 0
            for prev in reversed(cur):
                if carry_len + len(prev) + (1 if carry else 0) <= safe_overlap:
                    carry.insert(0, prev)
                    carry_len += len(prev) + (1 if len(carry) > 1 else 0)
                else:
                    break
            cursor += max(1, len(body) - carry_len)
            cur = carry
            cur_len = sum(len(x) for x in cur) + max(0, len(cur) - 1)

        cur.append(sent)
        cur_len += sent_len + (1 if len(cur) > 1 else 0)

    if cur:
        body = " ".join(cur)
        idx += 1
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}#C{idx:02d}",
                doc_id=doc_id,
                text=body,
                start_char=cursor,
                end_char=cursor + len(body),
                est_tokens=estimate_tokens(body),
            )
        )
    return chunks
