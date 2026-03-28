import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate


def build_vectorstore():
    loader = PyPDFLoader("clinical_guidelines.pdf")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
    )
    chunks = splitter.split_documents(docs)

    db = Chroma.from_documents(
        documents=chunks,
        embedding=GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-2-preview"
        ),
        persist_directory="./chroma_db",
    )
    return db


def build_chain(retriever):
    llm = ChatGoogleGenerativeAI(
        model="gemini-3-flash-preview",
        temperature=0,
    )

    system_prompt = (
        "You are a clinical assistant. Answer strictly using the given context. "
        "If the answer is not present, say you do not know.\n\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    qa = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, qa)


def main():
    if "GOOGLE_API_KEY" not in os.environ and "GEMINI_API_KEY" not in os.environ:
        raise ValueError("Set GOOGLE_API_KEY or GEMINI_API_KEY in environment")

    db = build_vectorstore()
    retriever = db.as_retriever(search_kwargs={"k": 3})
    rag = build_chain(retriever)

    while True:
        try:
            q = input("\nEnter your clinical question (or 'quit' to exit): ")
            if q.lower() in ['quit', 'exit', 'q']:
                break
            if not q.strip():
                continue
                
            res = rag.invoke({"input": q})

            print("\nQ:", q)
            print("\nA:", res["answer"])

            print("\n--- context used ---")
            for i, d in enumerate(res["context"]):
                print(f"\n[{i+1}] {d.page_content[:200]}")
                
        except (KeyboardInterrupt, EOFError):
            break
        except Exception as e:
            print(f"\nAn error occurred: {e}")
            break


if __name__ == "__main__":
    main()