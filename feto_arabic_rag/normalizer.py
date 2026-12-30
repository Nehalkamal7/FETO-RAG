"""Bilingual Arabic/English text normalization and tokenization.

Handles common Arabic retrieval mismatches:
- Removes tashkeel / diacritics (فتحة، ضمة، كسرة، شدة، تنوين، سكون) and tatweel (ـ)
- Normalizes alef variants (أ / إ / آ / ٱ -> ا)
- Normalizes alef maqsura (ى -> ي) and taa marbuta (ة -> ه)
- Converts Arabic-Indic digits (٠-٩) to ASCII (0-9)
- Preserves English tokens cleanly in mixed Arabic/English text
"""

from __future__ import annotations

import math
import re

_TASHKEEL_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL_RE = re.compile(r"\u0640")
_ALEF_RE = re.compile(r"[أإآٱ]")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_WORD_RE = re.compile(r"[\u0600-\u06FFa-zA-Z0-9]+")

AR_STOPWORDS = frozenset({
    "في", "من", "على", "الي", "الى", "عن", "مع", "هذا", "هذه", "ذلك", "تلك",
    "التي", "الذي", "الذين", "ما", "ماذا", "كيف", "متي", "متى", "اين", "أين",
    "هل", "او", "و", "ثم", "بل", "لكن", "ان", "أن", "إن", "كان", "كانت",
    "يكون", "تكون", "هي", "هو", "هم", "نحن", "انا", "انت", "كل", "بعض",
    "غير", "بين", "بعد", "قبل", "حتي", "حتى", "عند", "لا", "لم", "لن", "قد",
    "يا", "لي", "لك", "له", "لها", "لهم", "فيها", "فيه", "منها", "منه", "علية",
    "عليه", "عليها",
})

EN_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "why", "will", "with",
    "can", "do", "does", "did", "have", "has", "had", "not", "no",
})


def normalize_ar(text: str) -> str:
    """Normalize Arabic orthographic variants for robust search matching."""
    text = _TASHKEEL_RE.sub("", text)
    text = _TATWEEL_RE.sub("", text)
    text = _ALEF_RE.sub("ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    text = text.translate(_ARABIC_DIGITS)
    return text


def normalize_text(text: str) -> str:
    """Normalize mixed Arabic + English text."""
    return normalize_ar(text).lower().strip()


def light_stem_ar(token: str) -> str:
    """Very light Arabic prefix/suffix stripping (safe, conservative)."""
    if not token or not ("\u0600" <= token[0] <= "\u06FF"):
        return token
    t = token
    # Common definite/conjunction prefixes
    for pref in ("وال", "بال", "كال", "فال", "لل", "ال"):
        if t.startswith(pref) and len(t) - len(pref) >= 3:
            t = t[len(pref):]
            break
    # Common plural/possessive suffixes
    for suf in ("يات", "ات", "ون", "ين", "ان", "ها", "هم", "نا", "كم"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            t = t[:-len(suf)]
            break
    return t


def tokenize(text: str, *, remove_stopwords: bool = True, stem: bool = True) -> list[str]:
    """Tokenize mixed Arabic/English text into normalized retrieval terms."""
    norm = normalize_text(text)
    raw = _WORD_RE.findall(norm)
    out: list[str] = []
    for tok in raw:
        if len(tok) <= 1 and not tok.isdigit():
            continue
        if remove_stopwords and (tok in AR_STOPWORDS or tok in EN_STOPWORDS):
            continue
        out.append(light_stem_ar(tok) if stem else tok)
    return out


def is_arabic_dominant(text: str) -> bool:
    """Return True if Arabic characters make up a meaningful share of letters."""
    ar = sum(1 for c in text if "\u0600" <= c <= "\u06FF")
    en = sum(1 for c in text if ("a" <= c.lower() <= "z"))
    return ar > 0 and ar >= en * 0.5


def estimate_tokens(text: str) -> int:
    """Rough bilingual token count estimate (Arabic averages fewer chars/token)."""
    if not text.strip():
        return 0
    ar = sum(1 for c in text if "\u0600" <= c <= "\u06FF")
    other = len(text) - ar
    return max(1, math.ceil(ar / 2.6 + other / 4.0))
