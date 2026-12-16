from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import babynest_rag_poc as rag
import evaluate
from keyword_retriever import KeywordRetriever, tokenize


def docs(*texts):
    return [Document(page_content=t) for t in texts]


def test_tokenize_keeps_readings():
    assert tokenize("Blood pressure of 140/90 is HIGH") == ["blood", "pressure", "140/90", "high"]


def test_keyword_retriever_ranks_matching_chunk_first():
    retriever = KeywordRetriever(documents=docs("salt restriction and diet", "severe is 160/110", "normal is 120/80"), k=1)
    assert retriever.invoke("what is severe hypertension 160/110")[0].page_content == "severe is 160/110"


def test_keyword_retriever_returns_nothing_without_overlap():
    retriever = KeywordRetriever(documents=docs("salt restriction"), k=3)
    assert retriever.invoke("fetal heart rate") == []


def test_evaluate_scores_hits_and_refusals():
    questions = [
        {"question": "What is severe?", "expect": "160/110"},
        {"question": "What about diet?", "expect": "folic acid"},
        {"question": "Heart rate?", "unanswerable": True},
    ]
    retriever = KeywordRetriever(documents=docs("severe is 160/110", "diet and salt"), k=1)
    llm = FakeListChatModel(responses=["It is 160/110.", "Reduce salt.", "I do not know."])
    result = evaluate.evaluate(questions, retriever, rag.build_chain(retriever, llm=llm))
    assert result["hit_rate"] == 0.5
    assert result["misses"] == ["What about diet?"]
    assert result["answer_match"] == 0.5
    assert result["refusal_rate"] == 1.0


def test_bundled_questions_all_hit_with_default_settings(capsys):
    evaluate.main(["--chunk-sizes", "1000"])
    out = capsys.readouterr().out
    assert "| 1000 | 2 | 100% |" in out


def test_gemini_options_need_a_key(monkeypatch):
    import pytest
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        evaluate.main(["--answers"])


def test_each_gemini_run_gets_its_own_collection():
    from langchain_core.embeddings import DeterministicFakeEmbedding

    embeddings = DeterministicFakeEmbedding(size=16)
    for size in (1000, 300):
        chunks = rag.load_chunks(rag.DEFAULT_PDF, chunk_size=size, chunk_overlap=size // 5)
        retriever = evaluate.make_retriever("gemini", chunks, k=50, embeddings=embeddings)
        assert len(retriever.invoke("blood pressure")) == len(chunks)
