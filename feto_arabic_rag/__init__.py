"""FETO-ArabicRAG — Bilingual (Arabic / English) Hybrid RAG Engine."""

from .normalizer import normalize_ar, normalize_text, tokenize, estimate_tokens
from .chunker import chunk_text, Chunk
from .retriever import HybridRetriever, SearchResult
from .engine import ArabicRAGEngine

__all__ = [
    "normalize_ar",
    "normalize_text",
    "tokenize",
    "estimate_tokens",
    "chunk_text",
    "Chunk",
    "HybridRetriever",
    "SearchResult",
    "ArabicRAGEngine",
]
__version__ = "1.0.0"
