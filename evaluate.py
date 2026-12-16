"""Measure how well retrieval (and optionally the answers) hold up.

For each question in eval/questions.jsonl it checks whether the retrieved chunks
contain the expected phrase (hit@k). Questions marked "unanswerable" have no
answer in the PDF; with --answers the model is expected to say it doesn't know.

    python evaluate.py                                  # offline, keyword retriever
    python evaluate.py --retriever gemini --answers     # needs GEMINI_API_KEY
    python evaluate.py --chunk-sizes 1000,400,200 -k 2
"""
import argparse
import json
import os
import sys
import uuid

import babynest_rag_poc as rag
from keyword_retriever import KeywordRetriever

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_QUESTIONS = os.path.join(HERE, "eval", "questions.jsonl")
REFUSALS = ("do not know", "don't know", "not mentioned", "not provided", "not in the context", "no information")


def normalize(text):
    return " ".join(text.lower().split())


def load_questions(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_retriever(kind, chunks, k, embeddings=None):
    if kind == "keyword":
        return KeywordRetriever(documents=chunks, k=k)
    from langchain_chroma import Chroma

    # In memory, not the saved index. In-memory Chroma clients share one store
    # within a process, so each chunk size needs its own collection or the
    # chunks from earlier sizes are searched too.
    db = Chroma.from_documents(chunks, embeddings or rag.default_embeddings(),
                               collection_name=f"eval-{uuid.uuid4().hex}")
    return db.as_retriever(search_kwargs={"k": k})


def evaluate(questions, retriever, chain=None):
    answerable = [q for q in questions if not q.get("unanswerable")]
    hits, context_chars, answer_ok, refusal_ok = 0, 0, 0, 0
    misses = []
    for q in questions:
        docs = retriever.invoke(q["question"])
        context = normalize(" ".join(d.page_content for d in docs))
        context_chars += len(context)
        if not q.get("unanswerable"):
            if normalize(q["expect"]) in context:
                hits += 1
            else:
                misses.append(q["question"])
        if chain is not None:
            answer = normalize(chain.invoke({"input": q["question"]})["answer"])
            if q.get("unanswerable"):
                refusal_ok += any(r in answer for r in REFUSALS)
            else:
                answer_ok += normalize(q["expect"]) in answer
    result = {
        "hit_rate": hits / len(answerable) if answerable else 0.0,
        "avg_context_chars": round(context_chars / len(questions)) if questions else 0,
        "misses": misses,
    }
    if chain is not None:
        unanswerable = len(questions) - len(answerable)
        result["answer_match"] = answer_ok / len(answerable) if answerable else 0.0
        result["refusal_rate"] = refusal_ok / unanswerable if unanswerable else 0.0
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--retriever", choices=["keyword", "gemini"], default="keyword")
    parser.add_argument("--chunk-sizes", default="1000,400,200", help="comma-separated chunk sizes to compare")
    parser.add_argument("-k", type=int, default=2, help="chunks retrieved per question (default 2)")
    parser.add_argument("--answers", action="store_true", help="also generate answers with Gemini and score them")
    parser.add_argument("--pdf", default=rag.DEFAULT_PDF)
    parser.add_argument("--questions", default=DEFAULT_QUESTIONS)
    args = parser.parse_args(argv)

    needs_key = args.retriever == "gemini" or args.answers
    if needs_key and not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        sys.exit("--retriever gemini and --answers need GEMINI_API_KEY.")

    questions = load_questions(args.questions)
    header = "| chunk size | chunks | hit@{k} | avg context chars |".format(k=args.k)
    divider = "| --- | --- | --- | --- |"
    if args.answers:
        header += " answer match | says 'don't know' |"
        divider += " --- | --- |"
    print(f"{len(questions)} questions, {args.retriever} retriever\n")
    print(header)
    print(divider)

    all_misses = {}
    for size in (int(s) for s in args.chunk_sizes.split(",")):
        chunks = rag.load_chunks(args.pdf, chunk_size=size, chunk_overlap=min(rag.CHUNK_OVERLAP, size // 5))
        retriever = make_retriever(args.retriever, chunks, args.k)
        chain = rag.build_chain(retriever) if args.answers else None
        r = evaluate(questions, retriever, chain)
        row = f"| {size} | {len(chunks)} | {r['hit_rate']:.0%} | {r['avg_context_chars']} |"
        if args.answers:
            row += f" {r['answer_match']:.0%} | {r['refusal_rate']:.0%} |"
        print(row)
        if r["misses"]:
            all_misses[size] = r["misses"]

    for size, misses in all_misses.items():
        print(f"\nMissed at chunk size {size}:")
        for question in misses:
            print(f"  - {question}")


if __name__ == "__main__":
    main()
