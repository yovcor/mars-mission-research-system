"""
Phase 5: base RAG. Retrieve chunks, ask the LLM to answer ONLY from them, cite passages by number.

Usage:
    python src/generation/rag.py "Why is sending humans to Mars so difficult?"
    python src/generation/rag.py "How much radiation do astronauts receive?" --k 6 --provider ollama
"""
import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # make src/ importable

REFUSAL = "I can't answer that from the NASA reports in this collection."
DEFAULT_MIN_SIM = 0.70

SYSTEM = f"""You are a research assistant answering questions about human missions to Mars using ONLY the numbered passages from NASA technical reports provided in the user message.

Rules:
- Use only information stated in the passages. Do not use outside knowledge.
- Answer the specific question directly and include only the relevant facts.
- Cite every factual claim with the passage number in square brackets, like [2]. Use separate brackets for several sources, like [1][3].
- Refuse only if none of the passages contain enough information to answer. A passage may state a requested fact using different wording; do not refuse just because the question's wording is absent.
- If the passages do not contain enough information to answer, reply exactly: {REFUSAL}
- If passages disagree or are only partly relevant, say so briefly.
- Be concise: a short paragraph or a few bullet points."""


def build_prompt(question, chunks):
    blocks = []
    for i, c in enumerate(chunks, 1):
        pages = f"p. {c['page_start']}" if c["page_start"] == c["page_end"] else f"pp. {c['page_start']}-{c['page_end']}"
        blocks.append(f"[{i}] {c['title']} ({c['year']}), {pages}\n{c['text']}")
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def cited_numbers(answer):
    nums = set()
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer):
        nums.update(int(n) for n in re.split(r"\s*,\s*", group))
    return nums


def answer_question(question, retriever, llm, k=5, min_sim=DEFAULT_MIN_SIM):
    t0 = time.time()
    chunks = retriever.search(question, k=k)
    t_retrieve = time.time() - t0
    gate_sim = chunks[0].get("gate_sim", chunks[0]["similarity"]) if chunks else 0.0
    if not chunks or gate_sim < min_sim:
        return {"question": question, "answer": REFUSAL, "chunks": chunks, "cited": [], "declined_by_gate": True,
                "gate_sim": gate_sim, "latency": {"retrieve": t_retrieve, "generate": 0.0}}
    t1 = time.time()
    answer = llm(SYSTEM, build_prompt(question, chunks)).strip()
    t_generate = time.time() - t1
    cited = sorted(n for n in cited_numbers(answer) if 1 <= n <= len(chunks))
    return {"question": question, "answer": answer, "chunks": chunks, "cited": cited, "declined_by_gate": False,
            "gate_sim": gate_sim, "answer_numbers": sorted(cited_numbers(answer)), "latency": {"retrieve": t_retrieve, "generate": t_generate}}


def show(result):
    print(f"\nQ: {result['question']}\n\n{result['answer']}\n")
    if result["cited"]:
        print("Sources:")
        for n in result["cited"]:
            c = result["chunks"][n - 1]
            pages = f"p. {c['page_start']}" if c["page_start"] == c["page_end"] else f"pp. {c['page_start']}-{c['page_end']}"
            print(f"  [{n}] {c['title']} ({c['year']}), {pages}  {c['ntrs_url']}")
    lat = result["latency"]
    print(f"\n(retrieval {lat['retrieve']:.2f}s, generation {lat['generate']:.2f}s, "
          f"dense top similarity {result['gate_sim']:.3f})" if result["chunks"] else "")


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    from generation.llm import generate
    from retrieval.hybrid import build

    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--provider", default="anthropic", choices=["anthropic", "ollama"])
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--min-sim", type=float, default=DEFAULT_MIN_SIM,
                    help=f"decline without calling the LLM if dense top similarity is below this (default: {DEFAULT_MIN_SIM})")
    ap.add_argument("--retriever", default="dense", choices=["dense", "hybrid", "hybrid_rerank"])
    a = ap.parse_args()

    retriever = build(a.retriever)
    show(answer_question(a.question, retriever,
                         lambda s, u: generate(s, u, provider=a.provider, model=a.llm_model),
                         k=a.k, min_sim=a.min_sim))