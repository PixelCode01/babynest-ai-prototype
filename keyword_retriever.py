"""A small BM25 retriever that works offline.

Used as a baseline next to the Gemini embeddings and for running the
evaluation without an API key.
"""
import math
import re
from collections import Counter
from typing import List

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

TOKEN_RE = re.compile(r"[a-z0-9]+(?:/[0-9]+)?")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in", "is", "it",
    "of", "on", "or", "should", "the", "to", "what", "when", "which", "with", "does", "do",
}


def tokenize(text: str) -> List[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class KeywordRetriever(BaseRetriever):
    documents: List[Document]
    k: int = 3
    k1: float = 1.5
    b: float = 0.75

    def _scores(self, query: str) -> List[float]:
        docs_tokens = [tokenize(d.page_content) for d in self.documents]
        n = len(docs_tokens)
        avg_len = sum(len(t) for t in docs_tokens) / n if n else 0
        df = Counter(term for tokens in docs_tokens for term in set(tokens))
        scores = []
        for tokens in docs_tokens:
            tf = Counter(tokens)
            score = 0.0
            for term in tokenize(query):
                if term not in tf:
                    continue
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                norm = tf[term] + self.k1 * (1 - self.b + self.b * len(tokens) / (avg_len or 1))
                score += idf * tf[term] * (self.k1 + 1) / norm
            scores.append(score)
        return scores

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> List[Document]:
        scores = self._scores(query)
        ranked = sorted(range(len(self.documents)), key=lambda i: scores[i], reverse=True)
        return [self.documents[i] for i in ranked[: self.k] if scores[i] > 0]
