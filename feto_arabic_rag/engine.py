"""Grounded Bilingual RAG Engine with citations & hallucination guard."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path

from .chunker import Chunk, chunk_text
from .normalizer import is_arabic_dominant, tokenize
from .retriever import HybridRetriever, SearchResult

_SENT_RE = re.compile(r"(?<=[.!?؟۔\n])\s+")


@dataclass
class RAGAnswer:
    query: str
    language: str
    answer: str
    grounded: bool
    grounding_score: float
    provider: str
    citations: list[dict]

    def to_dict(self) -> dict:
        return asdict(self)


def compute_grounding(answer: str, contexts: list[str]) -> float:
    """Estimate fraction of answer content terms supported by retrieved chunks."""
    ans_toks = set(tokenize(answer))
    if not ans_toks:
        return 0.0
    ctx_toks: set[str] = set()
    for c in contexts:
        ctx_toks.update(tokenize(c))
    return round(len(ans_toks & ctx_toks) / len(ans_toks), 3)


def _extractive_answer(query: str, results: list[SearchResult], lang: str) -> str:
    """Zero-cost deterministic answer composed strictly from top matching sentences."""
    if not results:
        return (
            "لم أجد معلومات موثقة في المستندات للإجابة عن هذا السؤال."
            if lang == "ar"
            else "No grounded evidence was found in the indexed documents for this question."
        )
    q_toks = set(tokenize(query))
    scored_sents: list[tuple[float, str, str]] = []
    for res in results:
        for sent in _SENT_RE.split(res.chunk.text.strip()):
            s = sent.strip()
            if not s:
                continue
            s_toks = set(tokenize(s))
            overlap = len(q_toks & s_toks)
            score = overlap * 2.0 + res.bm25_score * 0.25
            if overlap > 0 or res == results[0]:
                scored_sents.append((score, s, res.chunk.chunk_id))
    scored_sents.sort(key=lambda x: x[0], reverse=True)
    picked: list[str] = []
    seen: set[str] = set()
    for _, s, cid in scored_sents:
        if s in seen:
            continue
        seen.add(s)
        picked.append(f"{s} [{cid}]")
        if len(picked) >= 2:
            break
    if not picked:
        top = results[0]
        picked.append(f"{top.chunk.text.strip()} [{top.chunk.chunk_id}]")
    return " ".join(picked)


def _call_gemini(query: str, results: list[SearchResult], lang: str, api_key: str) -> str:
    ctx = "\n\n".join(f"[{r.chunk.chunk_id}]\n{r.chunk.text}" for r in results)
    instr = (
        "أجب بالعربية فقط وبالاعتماد الحصري على السياق المرفق، واذكر رقم المصدر مثل [doc#C01]. "
        "إذا لم توجد المعلومة قل بوضوح: غير متوفر في المستندات."
        if lang == "ar"
        else "Answer in English strictly using the provided context and cite chunk IDs like [doc#C01]. "
        "If missing, reply: Not found in indexed documents."
    )
    body = json.dumps({
        "contents": [{"parts": [{"text": f"{instr}\n\nContext:\n{ctx}\n\nQuestion: {query}"}]}],
        "generationConfig": {"temperature": 0.1},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["candidates"][0]["content"]["parts"][0]["text"].strip()


class ArabicRAGEngine:
    """End-to-end bilingual RAG engine with local extractive & optional LLM mode."""

    def __init__(self, *, chunk_size: int = 380, overlap: int = 80) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks: list[Chunk] = []
        self._retriever: HybridRetriever | None = None

    def add_document(self, doc_id: str, text: str) -> int:
        new_chunks = chunk_text(text, doc_id=doc_id, chunk_size=self.chunk_size, overlap=self.overlap)
        self.chunks.extend(new_chunks)
        self._retriever = HybridRetriever(self.chunks)
        return len(new_chunks)

    def add_folder(self, folder: str | Path) -> dict[str, int]:
        counts: dict[str, int] = {}
        root = Path(folder)
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".txt", ".md"}:
                counts[p.name] = self.add_document(p.stem, p.read_text(encoding="utf-8", errors="ignore"))
        return counts

    def ask(
        self,
        query: str,
        *,
        top_k: int = 3,
        lang: str = "auto",
        provider: str = "local",
    ) -> RAGAnswer:
        detected = ("ar" if is_arabic_dominant(query) else "en") if lang == "auto" else lang
        if not self._retriever or not self.chunks:
            msg = "لا توجد مستندات مفهرسة بعد." if detected == "ar" else "No documents indexed yet."
            return RAGAnswer(query, detected, msg, False, 0.0, "local", [])

        results = self._retriever.search(query, top_k=top_k)
        used_provider = "local"
        if provider == "gemini" and os.environ.get("GEMINI_API_KEY") and results:
            try:
                answer = _call_gemini(query, results, detected, os.environ["GEMINI_API_KEY"])
                used_provider = "gemini-2.5-flash"
            except Exception:
                answer = _extractive_answer(query, results, detected)
        else:
            answer = _extractive_answer(query, results, detected)

        ctx_texts = [r.chunk.text for r in results]
        grounding = compute_grounding(answer, ctx_texts) if results else 0.0
        citations = [
            {
                "chunk_id": r.chunk.chunk_id,
                "doc_id": r.chunk.doc_id,
                "rrf_score": r.rrf_score,
                "bm25_score": r.bm25_score,
                "cosine_score": r.cosine_score,
                "matched_terms": list(r.matched_terms),
                "preview": r.chunk.text[:220] + ("…" if len(r.chunk.text) > 220 else ""),
            }
            for r in results
        ]
        return RAGAnswer(
            query=query,
            language=detected,
            answer=answer,
            grounded=bool(results) and grounding >= 0.45,
            grounding_score=grounding,
            provider=used_provider,
            citations=citations,
        )


SAMPLE_DOCS: dict[str, str] = {
    "company_policy_ar": (
        "سياسة العمل والموارد البشرية في شركة أفق للتقنية: يحق لكل موظف بدوام كامل الحصول على 21 يوم إجازة سنوية مدفوعة الأجر. "
        "يمكن العمل عن بُعد يومين أسبوعياً بموافقة مدير المشروع المباشر. "
        "يتم صرف الرواتب في اليوم الثامن والعشرين من كل شهر ميلادي عبر التحويل البنكي. "
        "سياسة الدعم الفني: يجب الرد على بلاغات العملاء الحرجة خلال ساعتين بحد أقصى، وتُوثّق جميع المهام داخل نظام أودو (Odoo)."
    ),
    "pmfeto_architecture_en": (
        "pmfetoai is a multi-tenant desktop PM Command Center built with Tauri v2, Next.js static export, FastAPI, and Supabase PostgreSQL. "
        "Tenant isolation is enforced directly at the database layer using Row Level Security (RLS) and Security Definer RPC functions. "
        "Odoo, Jira, Notion, ClickUp, and Slack credentials are encrypted server-side using Fernet before storage in PostgreSQL."
    ),
}
