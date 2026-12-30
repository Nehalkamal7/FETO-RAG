# FETO-ArabicRAG — محرك بحث واسترجاع هجين (عربي / إنجليزي)

> **Part of the FETO Ecosystem** — *Fast execution · Engineered foundations · Turnkey delivery · Orchestrated workflows*

Pure **Python** hybrid **RAG (Retrieval-Augmented Generation)** engine built specifically for **Arabic (RTL) & English (LTR)** documents — **zero paid dependencies, zero external vector DB required**.

## Preview

![FETO-ArabicRAG Bilingual UI](docs/screenshot.png)

## لماذا هذا المشروع؟ (Why FETO-ArabicRAG?)
معظم أنظمة الـ RAG الجاهزة تفشل مع النصوص العربية بسبب الهمزات (`أ/إ/آ`) والتشكيل والتاء المربوطة (`ة/ه`) والألف المقصورة (`ى/ي`).  
**FETO-ArabicRAG** يحل المشكلة في Python نظيف من الصفر:
- **Arabic + English Normalizer:** إزالة التشكيل والتطويل، توحيد الهمزات، تحويل الأرقام الهندية (`٠-٩ → 0-9`)، مع Light Stemming آمن.
- **Sentence-Aware Bilingual Chunker:** تقطيع يحترم علامات الترقيم العربية والإنجليزية (`؟ . ! ।`) مع Overlap آمن وحساب توكنز أدق للعربية.
- **Hybrid BM25 + TF-IDF Cosine + RRF:** دمج الترتيبين باستخدام Reciprocal Rank Fusion للوصول لأعلى دقة بدون سيرفرات.
- **Grounding & Citation Guard:** يرفق رقم المصدر `[doc#C01]` ويحسب نسبة الـ Grounding لتقليل الـ Hallucination.
- **Local Bilingual Web UI (AR RTL / EN LTR):** واجهة كاملة بالعربي والإنجليزي تُشغّل بأمر Python واحد.
- **Optional Gemini 2.5 Flash Mode:** إذا أردت توليد إجابة حرة باستخدام `GEMINI_API_KEY` المجاني.

## Quick Start

```bash
pip install -e .

# 1. Instant bilingual AR + EN demo
feto-rag demo

# 2. Launch local bilingual RTL/LTR web UI
feto-rag serve

# 3. Query any folder of .txt / .md files
feto-rag ask --docs ./my_docs --query "كم يوم اجازة سنوية؟"

# 4. Run tests
pytest -q
```

## Architecture
`normalizer.py` → `chunker.py` → `retriever.py` (`BM25` + `TF-IDF Cosine` + `RRF`) → `engine.py` (Extractive + Grounding Guard + optional Gemini 2.5 Flash) → `cli.py` (CLI + HTTP Server).
