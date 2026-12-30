# FETO-RAG — محرك بحث واسترجاع هجين (عربي / إنجليزي)

[![Live App — GitHub Pages](https://img.shields.io/badge/Try%20Live-GitHub%20Pages-111113?style=flat-square)](https://nehalkamal7.github.io/FETO-RAG/)
[![Live Space — Hugging Face](https://img.shields.io/badge/Live%20Space-Hugging%20Face-111113?style=flat-square&logo=huggingface)](https://huggingface.co/spaces/nehalkamal7/feto-rag)
> **Part of the FETO Ecosystem** — *Fast execution · Engineered foundations · Turnkey delivery · Orchestrated workflows*

**جرّبه فوراً بدون أي كود أو تحميل!**  
افتح الرابط مباشرة من الموبايل أو اللاب:
- **GitHub Pages:** https://nehalkamal7.github.io/FETO-RAG/
- **Hugging Face Space:** https://huggingface.co/spaces/nehalkamal7/feto-rag

## Preview

![FETO-RAG Bilingual UI](docs/screenshot.png)

## Features
- **Zero-Code Live App (`index.html`):** Works instantly in any browser — Arabic (RTL) & English (LTR), upload `.txt/.md` files, optional Gemini 2.5 Flash key stored only in your browser.
- **Arabic + English Normalizer:** Removes tashkeel/tatweel, normalizes hamzas (`أ/إ/آ`), `ة/ه`, `ى/ي`, and Arabic-Indic digits (`٠-٩ → 0-9`).
- **Hybrid BM25 + TF-IDF Cosine + RRF Retrieval:** Grounded answers with chunk citations `[doc#C01]` and hallucination/grounding score.
- **Pure Python Package + CLI + `pytest`:** Included for developers who want to integrate it into Python backends or run locally.

## Optional — Run Python Package Locally

```bash
pip install -e .
feto-rag demo     # Bilingual AR + EN offline demo
feto-rag serve    # Local RTL/LTR web server
pytest -q
```
