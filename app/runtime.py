import os
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@lru_cache(maxsize=1)
def _load_runtime():
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")

    from generation.llm import generate
    from generation.rag import DEFAULT_MIN_SIM, answer_question
    from retrieval.hybrid import build

    retriever_kind = os.getenv("RAG_RETRIEVER", "hybrid_rerank")
    chunks = os.getenv("RAG_CHUNKS", "data/processed/chunks_400.jsonl")
    embedding_model = os.getenv("RAG_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    reranker_model = os.getenv("RAG_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    rerank_top = int(os.getenv("RAG_RERANK_TOP", "20"))
    provider = os.getenv("RAG_PROVIDER", "ollama")
    llm_model = os.getenv("RAG_LLM_MODEL", "llama3.1:8b")
    min_sim = float(os.getenv("RAG_MIN_SIM", str(DEFAULT_MIN_SIM)))
    retriever = build(
        retriever_kind,
        chunks=chunks,
        model=embedding_model,
        reranker_model=reranker_model,
        rerank_top=rerank_top,
    )
    return answer_question, retriever, provider, llm_model, min_sim, generate


def answer_with_sources(question: str, k: int = 4) -> dict:
    answer_question, retriever, provider, llm_model, min_sim, generate = _load_runtime()
    return answer_question(
        question,
        retriever,
        lambda system, user: generate(
            system,
            user,
            provider=provider,
            model=llm_model,
        ),
        k=k,
        min_sim=min_sim,
    )
