import shutil

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import babynest_rag_poc as rag

PDF = rag.DEFAULT_PDF


@pytest.fixture
def embeddings():
    return DeterministicFakeEmbedding(size=32)


def build(db_dir, embeddings, **kwargs):
    return rag.build_vectorstore(PDF, str(db_dir), embeddings=embeddings,
                                 embedding_name="fake", log=lambda *_: None, **kwargs)


def count(db):
    return len(db.get()["ids"])


def test_pdf_splits_into_chunks():
    chunks = rag.load_chunks(PDF)
    assert chunks
    assert all(len(c.page_content) <= rag.CHUNK_SIZE for c in chunks)
    assert any("160/110" in c.page_content for c in chunks)


def test_index_is_reused_not_duplicated(tmp_path, embeddings):
    db_dir = tmp_path / "db"
    first = count(build(db_dir, embeddings))
    second = count(build(db_dir, embeddings))
    assert first == second == len(rag.load_chunks(PDF))


def test_index_rebuilds_when_pdf_changes(tmp_path, embeddings):
    db_dir = tmp_path / "db"
    build(db_dir, embeddings)
    pdf_copy = tmp_path / "guide.pdf"
    shutil.copy(PDF, pdf_copy)
    with open(pdf_copy, "ab") as f:
        f.write(b"\n% changed\n")
    log = []
    rag.build_vectorstore(str(pdf_copy), str(db_dir), embeddings=embeddings,
                          embedding_name="fake", log=log.append)
    assert log and log[0].startswith("Indexing")


def test_rebuild_flag_forces_reindex(tmp_path, embeddings):
    db_dir = tmp_path / "db"
    build(db_dir, embeddings)
    log = []
    rag.build_vectorstore(PDF, str(db_dir), embeddings=embeddings,
                          embedding_name="fake", rebuild=True, log=log.append)
    assert log[0].startswith("Indexing")


def test_chain_answers_with_context(tmp_path, embeddings):
    db = build(tmp_path / "db", embeddings)
    llm = FakeListChatModel(responses=["I do not know."])
    chain = rag.build_chain(db.as_retriever(search_kwargs={"k": 2}), llm=llm)
    out = rag.ask(chain, "What is the normal heart rate?")
    assert "A: I do not know." in out
    assert "[1] (page 1)" in out
    assert "[3]" not in out

    quiet = rag.ask(chain, "anything", show_context=False)
    assert "context used" not in quiet


def test_main_requires_api_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="API_KEY"):
        rag.main(["-q", "hi"])


def test_main_checks_pdf_exists(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    with pytest.raises(SystemExit, match="PDF not found"):
        rag.main(["--pdf", str(tmp_path / "missing.pdf")])


def test_prompt_numbers_chunks_like_the_printed_context(tmp_path, embeddings):
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    prompts = []

    def fake_llm(prompt_value):
        prompts.append(prompt_value.to_string())
        return AIMessage(content="Severe hypertension is 160/110 or higher [1].")

    db = build(tmp_path / "db", embeddings)
    chain = rag.build_chain(db.as_retriever(search_kwargs={"k": 2}), llm=RunnableLambda(fake_llm))
    out = rag.ask(chain, "What is severe hypertension?")

    prompt = prompts[0]
    assert "cite the excerpt" in prompt
    assert "[1] " in prompt and "[2] " in prompt and "[3] " not in prompt
    assert "A: Severe hypertension is 160/110 or higher [1]." in out
    # the chunk shown as [1] under "context used" is the one numbered [1] in the prompt
    shown = out.split("--- context used ---")[1].strip().splitlines()[0]
    first_words = shown.split(") ", 1)[1][:40]
    assert "[1] " + " ".join(first_words.split()) in " ".join(prompt.split())
