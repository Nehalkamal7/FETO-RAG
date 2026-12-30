from feto_arabic_rag import ArabicRAGEngine, chunk_text, normalize_ar, tokenize
from feto_arabic_rag.engine import SAMPLE_DOCS


def test_arabic_normalization_handles_diacritics_and_variants():
    assert normalize_ar("إِجَازَةٌ سَنَوِيَّةٌ مَدْفُوعَةٌ") == "اجازه سنويه مدفوعه"
    assert normalize_ar("أحمد وإبراهيم وآمنة") == "احمد وابراهيم وامنه"
    assert normalize_ar("٢١ يوم") == "21 يوم"


def test_chunker_prevents_infinite_loop_when_overlap_exceeds_size():
    text = "First sentence here. Second sentence follows. Third sentence ends it."
    chunks = chunk_text(text, doc_id="d1", chunk_size=25, overlap=999)
    assert len(chunks) >= 2
    assert all(c.doc_id == "d1" for c in chunks)


def test_hybrid_rag_matches_arabic_query_without_diacritics_or_hamza():
    eng = ArabicRAGEngine()
    for k, v in SAMPLE_DOCS.items():
        eng.add_document(k, v)
    ans = eng.ask("كم يوم اجازه سنويه للموظف؟")
    assert ans.language == "ar"
    assert ans.grounded is True
    assert "21" in ans.answer
    assert ans.citations[0]["doc_id"] == "company_policy_ar"


def test_hybrid_rag_handles_english_query_with_citations():
    eng = ArabicRAGEngine()
    for k, v in SAMPLE_DOCS.items():
        eng.add_document(k, v)
    ans = eng.ask("How does pmfetoai enforce tenant isolation?")
    assert ans.language == "en"
    assert ans.grounded is True
    assert "Row Level Security" in ans.answer
    assert "pmfeto_architecture_en" in ans.citations[0]["doc_id"]


def test_bilingual_tokenizer_removes_stopwords():
    toks = tokenize("ما هي سياسة الاجازات in the company")
    assert "هي" not in toks
    assert "the" not in toks
    assert "company" in toks
