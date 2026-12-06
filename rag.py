"""Retrieval-augmented generation over the sample documents.

Modes
-----
demo (default, no API keys needed):
  * Embeddings: deterministic hashing embeddings (stdlib + numpy) — a
    bag-of-words hashing vectoriser. Good enough to demonstrate retrieval
    mechanics offline; clearly NOT a semantic model.
  * Index: FAISS (IndexFlatIP) when faiss-cpu is installed, otherwise an
    equivalent numpy cosine-similarity search.
  * Answers: extractive — the answer is composed from the top retrieved
    passages and labelled DEMO MODE.

live (OPENAI_API_KEY or AZURE_OPENAI_* set in the environment):
  * Embeddings + chat via LangChain (OpenAI or Azure OpenAI), FAISS vector
    store from langchain-community when available.

The chunking, retrieval interface and API surface are identical in both modes.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DOCS_DIR = Path(__file__).parent / "sample_docs"
EMBED_DIM = 512
CHUNK_CHARS = 600
CHUNK_OVERLAP = 100


# ---------------------------------------------------------------- chunking
@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int


def chunk_text(text: str, source: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """Split text into overlapping character chunks on paragraph boundaries."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[Chunk] = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= size:
            current = f"{current}\n{para}" if current else para
        else:
            if current:
                chunks.append(Chunk(current, source, len(chunks)))
            tail = current[-overlap:] if overlap and current else ""
            if " " in tail:  # don't start the overlap mid-word
                tail = tail.split(" ", 1)[1]
            current = f"{tail}\n{para}" if tail else para
    if current:
        chunks.append(Chunk(current, source, len(chunks)))
    return chunks


def load_chunks(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.txt")):
        chunks.extend(chunk_text(path.read_text(), path.name))
    return chunks


# ------------------------------------------------------------- embeddings
class HashingEmbedder:
    """Deterministic bag-of-words hashing embeddings (demo/offline use)."""

    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                digest = hashlib.md5(token.encode()).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vectors[i, idx] += sign
            norm = np.linalg.norm(vectors[i])
            if norm > 0:
                vectors[i] /= norm
        return vectors


# ------------------------------------------------------------------ index
@dataclass
class VectorIndex:
    """Cosine-similarity index over chunk embeddings (FAISS or numpy)."""

    chunks: list[Chunk]
    embeddings: np.ndarray
    _faiss_index: object | None = field(default=None, repr=False)

    @classmethod
    def build(cls, chunks: list[Chunk], embeddings: np.ndarray) -> "VectorIndex":
        index = cls(chunks=chunks, embeddings=embeddings)
        try:
            import faiss

            faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
            faiss_index.add(embeddings)
            index._faiss_index = faiss_index
        except ImportError:
            index._faiss_index = None
        return index

    @property
    def backend(self) -> str:
        return "faiss" if self._faiss_index is not None else "numpy"

    def search(self, query_vector: np.ndarray, k: int = 3) -> list[tuple[Chunk, float]]:
        if self._faiss_index is not None:
            scores, idxs = self._faiss_index.search(query_vector.reshape(1, -1), k)
            return [(self.chunks[i], float(s)) for i, s in zip(idxs[0], scores[0]) if i >= 0]
        scores = self.embeddings @ query_vector
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]


# ------------------------------------------------------------- generation
def detect_mode() -> str:
    """'live' when real LLM credentials are present, otherwise 'demo'."""
    if os.getenv("CHATBOT_MODE") == "demo" or os.getenv("RAG_MODE") == "demo":
        return "demo"
    if os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT"):
        return "live"
    if os.getenv("OPENAI_API_KEY"):
        return "live"
    return "demo"


def _live_answer(question: str, context: str) -> str:
    """Answer with LangChain chat models (OpenAI or Azure OpenAI)."""
    from langchain_core.messages import HumanMessage, SystemMessage

    if os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT"):
        from langchain_openai import AzureChatOpenAI

        llm = AzureChatOpenAI(
            azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01"),
            temperature=0,
        )
    else:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    messages = [
        SystemMessage(content="Answer using only the provided context. "
                              "If the context does not contain the answer, say so."),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}"),
    ]
    return str(llm.invoke(messages).content)


@dataclass
class RagEngine:
    """Load docs, build the index, answer questions."""

    mode: str = "demo"
    index: VectorIndex | None = None
    embedder: HashingEmbedder = field(default_factory=HashingEmbedder)

    def __post_init__(self) -> None:
        chunks = load_chunks()
        embeddings = self.embedder.embed([c.text for c in chunks])
        self.index = VectorIndex.build(chunks, embeddings)

    def ask(self, question: str, k: int = 3) -> dict:
        assert self.index is not None
        query_vector = self.embedder.embed([question])[0]
        hits = self.index.search(query_vector, k=k)
        context = "\n\n".join(chunk.text for chunk, _ in hits)
        sources = sorted({chunk.source for chunk, _ in hits})
        if self.mode == "live":
            try:
                answer = _live_answer(question, context)
            except Exception as exc:  # fall back rather than fail the request
                answer = self._demo_answer(question, hits) + f"\n\n[Live LLM call failed: {exc}]"
                return {"answer": answer, "sources": sources, "mode": "demo-fallback",
                        "index_backend": self.index.backend}
            return {"answer": answer, "sources": sources, "mode": "live",
                    "index_backend": self.index.backend}
        return {"answer": self._demo_answer(question, hits), "sources": sources,
                "mode": "demo", "index_backend": self.index.backend}

    @staticmethod
    def _demo_answer(question: str, hits: list[tuple[Chunk, float]]) -> str:
        best = hits[0][0].text if hits else "No relevant passage was found."
        return (
            "[DEMO MODE — extractive answer, no LLM was called]\n"
            f"Most relevant passage for \"{question}\":\n\n{best}"
        )
