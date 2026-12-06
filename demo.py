"""CLI demo: build the index over sample_docs/ and answer sample questions.

Runs with no API keys (demo mode). Set OPENAI_API_KEY or the AZURE_OPENAI_*
variables to use a real LLM for generation — retrieval works the same way.

    python demo.py
    python demo.py "How often are silver tables refreshed?"
"""
from __future__ import annotations

import sys

from rag import RagEngine, detect_mode

QUESTIONS = [
    "What happens when a critical data quality check fails?",
    "How is a slowly changing dimension type 2 handled?",
    "Who can access bronze tables and why is access restricted?",
    "What are the freshness SLAs for silver sales tables?",
]


def main() -> None:
    engine = RagEngine(mode=detect_mode())
    print(f"=== RAG demo (mode: {engine.mode}, index backend: {engine.index.backend}) ===")
    print(f"Indexed {len(engine.index.chunks)} chunks from sample_docs/\n")
    questions = sys.argv[1:] or QUESTIONS
    for question in questions:
        result = engine.ask(question)
        print(f"Q: {question}")
        print(f"A: {result['answer']}")
        print(f"Sources: {', '.join(result['sources'])}\n")


if __name__ == "__main__":
    main()
