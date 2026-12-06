"""FastAPI service for the RAG demo.

    uvicorn app:app --reload
    curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
         -d '{"question": "What happens when a critical data quality check fails?"}'
"""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from rag import RagEngine, detect_mode

app = FastAPI(title="RAG Document Q&A", version="1.0.0")
engine = RagEngine(mode=detect_mode())


class AskRequest(BaseModel):
    question: str
    k: int = 3


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    mode: str
    index_backend: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "mode": engine.mode, "index_backend": engine.index.backend}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> dict:
    return engine.ask(request.question, k=request.k)
