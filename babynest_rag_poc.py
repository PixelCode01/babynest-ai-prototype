"""Answer clinical questions from a guideline PDF using retrieval-augmented generation.

The PDF is split into chunks, embedded with Gemini and stored in a local Chroma
database. Each question retrieves the closest chunks and the model is told to
answer only from them.
"""
import argparse
import hashlib
import json
import os
import sys

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnableLambda

HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_PDF = os.path.join(HERE, "clinical_guidelines.pdf")
DEFAULT_DB_DIR = os.path.join(HERE, "chroma_db")
MANIFEST_NAME = "babynest_manifest.json"

CHAT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3-flash-preview")
EMBEDDING_MODEL = os.environ.get("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-2-preview")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

SYSTEM_PROMPT = (
    "You are a clinical assistant. Answer strictly using the numbered excerpts below. "
    "After each statement, cite the excerpt it comes from, like [1] or [1][2]. "
    "If the answer is not present, say you do not know.\n\n{context}"
)
# Each chunk goes into the prompt with the same number the CLI prints next to
# it under "context used", so a citation in the answer points at a visible chunk.
DOCUMENT_PROMPT = PromptTemplate.from_template("[{ref}] {page_content}")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def index_manifest(pdf_path, embedding_name):
    """What the stored index was built from. A mismatch means it is stale."""
    return {
        "pdf_sha256": file_sha256(pdf_path),
        "embedding_model": embedding_name,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }


def read_manifest(db_dir):
    try:
        with open(os.path.join(db_dir, MANIFEST_NAME)) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def load_chunks(pdf_path, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from pypdf import PdfReader

    docs = [
        Document(page_content=page.extract_text() or "", metadata={"source": pdf_path, "page": number})
        for number, page in enumerate(PdfReader(pdf_path).pages)
    ]
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def default_embeddings():
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)


def build_vectorstore(pdf_path=DEFAULT_PDF, db_dir=DEFAULT_DB_DIR, embeddings=None,
                      embedding_name=EMBEDDING_MODEL, rebuild=False, log=print):
    """Open the stored index, or build it if it is missing or out of date.

    Earlier versions re-embedded the PDF on every run and added the chunks to the
    same collection again, so the database filled up with duplicates.
    """
    from langchain_chroma import Chroma

    embeddings = embeddings or default_embeddings()
    manifest = index_manifest(pdf_path, embedding_name)

    if not rebuild and read_manifest(db_dir) == manifest:
        log(f"Using existing index in {db_dir}")
        return Chroma(persist_directory=db_dir, embedding_function=embeddings)

    # Clear the old collection through Chroma rather than deleting the folder,
    # which breaks any client that already has the database open.
    Chroma(persist_directory=db_dir, embedding_function=embeddings).delete_collection()

    chunks = load_chunks(pdf_path)
    log(f"Indexing {len(chunks)} chunks from {os.path.basename(pdf_path)}")
    db = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=db_dir)
    with open(os.path.join(db_dir, MANIFEST_NAME), "w") as f:
        json.dump(manifest, f, indent=2)
    return db


def default_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0)


def number_chunks(docs):
    """Copy the retrieved chunks with their citation number (1-based) in metadata["ref"]."""
    return [Document(page_content=d.page_content, metadata={**d.metadata, "ref": i})
            for i, d in enumerate(docs, 1)]


def build_chain(retriever, llm=None):
    from langchain_classic.chains import create_retrieval_chain
    from langchain_classic.chains.combine_documents import create_stuff_documents_chain

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
    ])
    qa = create_stuff_documents_chain(llm or default_llm(), prompt, document_prompt=DOCUMENT_PROMPT)
    numbered = RunnableLambda(lambda x: x["input"]) | retriever | RunnableLambda(number_chunks)
    return create_retrieval_chain(numbered, qa)


def format_result(question, result, show_context=True):
    lines = [f"Q: {question}", "", f"A: {result['answer']}"]
    if show_context:
        lines += ["", "--- context used ---"]
        for i, doc in enumerate(result["context"], 1):
            page = doc.metadata.get("page")
            where = f" (page {page + 1})" if isinstance(page, int) else ""
            snippet = " ".join(doc.page_content.split())[:200]
            lines.append(f"[{i}]{where} {snippet}")
    return "\n".join(lines)


def ask(rag, question, show_context=True):
    return format_result(question, rag.invoke({"input": question}), show_context)


def interactive(rag, show_context=True):
    while True:
        try:
            question = input("\nEnter your clinical question (or 'quit' to exit): ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return
        if question.lower() in ("quit", "exit", "q"):
            return
        if not question:
            continue
        try:
            print()
            print(ask(rag, question, show_context))
        except KeyboardInterrupt:
            print("\nCancelled.")
        except Exception as exc:  # network or API errors shouldn't end the session
            print(f"\nCould not answer that: {exc}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-q", "--question", help="ask one question and exit")
    parser.add_argument("--pdf", default=DEFAULT_PDF, help="guideline PDF to index")
    parser.add_argument("--db-dir", default=DEFAULT_DB_DIR, help="where the Chroma index is stored")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the index even if it is up to date")
    parser.add_argument("-k", type=int, default=3, help="number of chunks to retrieve (default 3)")
    parser.add_argument("--retriever", choices=["gemini", "keyword"], default="gemini",
                        help="gemini embeddings (default) or offline keyword search (BM25)")
    parser.add_argument("--no-context", action="store_true", help="don't print the retrieved chunks")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        sys.exit("Set GOOGLE_API_KEY or GEMINI_API_KEY first.")
    if not os.path.isfile(args.pdf):
        sys.exit(f"PDF not found: {args.pdf}")
    if args.k < 1:
        sys.exit("-k must be at least 1")

    if args.retriever == "keyword":
        from keyword_retriever import KeywordRetriever
        retriever = KeywordRetriever(documents=load_chunks(args.pdf), k=args.k)
    else:
        retriever = build_vectorstore(args.pdf, args.db_dir, rebuild=args.rebuild).as_retriever(search_kwargs={"k": args.k})
    rag = build_chain(retriever)

    if args.question:
        print(ask(rag, args.question, not args.no_context))
    else:
        interactive(rag, not args.no_context)


if __name__ == "__main__":
    main()
