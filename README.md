# RAG Document Q&A — LangChain + FAISS + FastAPI

Retrieval-augmented generation over a small set of included sample documents
(a fictional lakehouse handbook, a Delta Lake guide and a data-quality
policy). Documents are chunked, embedded, indexed for similarity search, and
the retrieved passages ground the answer.

## What it demonstrates

- The full RAG pipeline: load → chunk (paragraph-aware, overlapping) → embed
  → vector index → retrieve top-k → generate a grounded answer with sources
- Vector search with FAISS (`IndexFlatIP` over normalised embeddings =
  cosine similarity), with an equivalent numpy fallback when FAISS is absent
- Two clearly separated modes:
  - **Demo mode (default, no API keys):** deterministic hashing embeddings and
    extractive answers composed from the retrieved passages — the retrieval
    mechanics are fully real; only the embedding/generation models are stubs,
    and every answer is labelled `[DEMO MODE]`
  - **Live mode:** set `OPENAI_API_KEY` (or `AZURE_OPENAI_API_KEY` +
    `AZURE_OPENAI_ENDPOINT` + `AZURE_OPENAI_DEPLOYMENT`) and generation is done
    by a LangChain chat model instructed to answer only from the context
- A FastAPI service (`/health`, `/ask`) plus a CLI demo

## Tech stack

Python · LangChain · FAISS · FastAPI · OpenAI / Azure OpenAI · numpy

## Architecture

```mermaid
flowchart LR
    DOCS[sample_docs/*.txt] --> CHUNK[chunking<br/>paragraph-aware, overlap]
    CHUNK --> EMB[embeddings<br/>hashing demo / OpenAI live]
    EMB --> IDX[(FAISS index<br/>or numpy fallback)]
    Q[Question] --> RET[retrieve top-k]
    IDX --> RET
    RET --> GEN[generate<br/>extractive demo / LLM live]
    GEN --> API[FastAPI /ask<br/>answer + sources]
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # only needed for live mode; fill in your own key
```

## Run the demo

```bash
python demo.py                       # CLI: 4 sample questions, demo mode
python demo.py "How often are silver tables refreshed?"
uvicorn app:app --port 8000          # API: POST /ask, GET /health
```

## Project structure

```
rag.py          chunking, embeddings, vector index, answer generation
app.py          FastAPI service (/health, /ask)
demo.py         CLI demo with sample questions
sample_docs/    the three fictional documents being searched
.env.example    environment-variable template for live mode
```

## Skills demonstrated

RAG system design · document chunking strategies · embeddings and vector
search (FAISS) · prompt grounding ("answer only from context") · LLM provider
abstraction (OpenAI vs Azure OpenAI) · FastAPI service design · graceful
offline/demo fallbacks
