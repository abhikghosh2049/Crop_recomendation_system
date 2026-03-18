# agent/rag/retriever.py
"""
Traditional RAG using TF-IDF over knowledge base .txt files.
No vector DB needed - works fully offline with scikit-learn.
"""
import os, sys, glob
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

KB_DIR = os.path.join(PROJECT_ROOT, "knowledge_base")


class RAGRetriever:
    def __init__(self, chunk_size: int = 180, chunk_overlap: int = 30):
        self.chunk_size    = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks: list  = []
        self.sources: list = []
        self.vectorizer    = None
        self.matrix        = None
        self._build()

    def _load_docs(self):
        docs = []
        for ext in ("*.txt", "*.md"):
            for path in sorted(glob.glob(os.path.join(KB_DIR, ext))):
                with open(path, encoding="utf-8") as f:
                    docs.append((os.path.basename(path), f.read()))
        return docs

    def _chunk(self, text: str, source: str):
        words = text.split()
        step  = max(1, self.chunk_size - self.chunk_overlap)
        for i in range(0, len(words), step):
            chunk = " ".join(words[i: i + self.chunk_size])
            if len(chunk.strip()) > 20:
                self.chunks.append(chunk)
                self.sources.append(source)

    def _build(self):
        docs = self._load_docs()
        if not docs:
            print("[RAG] No documents found in knowledge_base/")
            return
        for src, content in docs:
            self._chunk(content, src)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, stop_words="english")
        self.matrix     = self.vectorizer.fit_transform(self.chunks)
        print(f"[RAG] Built index: {len(self.chunks)} chunks from {len(docs)} docs")

    def add_document(self, text: str, source: str = "user_upload"):
        prev = len(self.chunks)
        self._chunk(text, source)
        if len(self.chunks) > prev and self.vectorizer:
            self.matrix = self.vectorizer.fit_transform(self.chunks)

    def retrieve(self, query: str, top_k: int = 4) -> list:
        if not self.chunks or self.vectorizer is None:
            return []
        q_vec  = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [
            {"chunk": self.chunks[i], "source": self.sources[i], "score": round(float(scores[i]), 4)}
            for i in top_idx if scores[i] > 0.04
        ]

    def build_context(self, query: str, top_k: int = 4) -> str:
        hits = self.retrieve(query, top_k)
        if not hits:
            return "No relevant knowledge base content found."
        parts = [f"[{h['source']} | score:{h['score']}]\n{h['chunk']}" for h in hits]
        return "\n\n---\n\n".join(parts)


_retriever = None

def get_retriever() -> RAGRetriever:
    global _retriever
    if _retriever is None:
        _retriever = RAGRetriever()
    return _retriever
