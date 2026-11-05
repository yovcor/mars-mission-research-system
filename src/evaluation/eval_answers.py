"""
Phase 6d: generate answers for the test set and compute the cheap automatic metrics (no judge model needed).
Everything is saved so that RAGAS / manual review can score the same answers later.

Usage:
    python src/evaluation/eval_answers.py --tag hybrid_llama --limit 5        # quick trial run first
    python src/evaluation/eval_answers.py --tag hybrid_llama                  # full dev split (resumable)
    python src/evaluation/eval_answers.py --tag hybrid_llama --summary-only
    python src/evaluation/eval_answers.py --tag rerank_llama --retriever hybrid_rerank --reranker cross-encoder/ms-marco-MiniLM-L-6-v2 --rerank-top 20 --reuse-from hybrid_llama
    python src/evaluation/eval_answers.py --tag rerank_followup --retriever hybrid_rerank --k 8 --ids Q003 Q004 Q021 Q033

Per question it saves: answer, contexts, which passages were cited, whether the system declined, latency.
Automatic metrics:
  - refusal: share of out-of-scope questions declined; share of answerable questions wrongly declined
  - citation rate: answered questions with at least one valid [n] citation; invalid [n] citations
  - gold citation precision: share of cited passages that come from a gold document
  - context_has_gold: a gold document was among the passages given to the LLM
  - "with gate" table: what refusal would look like if a dense-similarity gate were added (no re-run needed)
Outputs: data/eval/results/answers_<tag>.jsonl and answers_<tag>_summary.json
"""
import argparse
import csv
import hashlib
import json
import re
import time
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generation.rag import DEFAULT_MIN_SIM

TESTSET = Path("data/eval/testset.csv")
OUT_DIR = Path("data/eval/results")
REFUSAL_RE = re.compile(r"(can['\u2019]t|cannot|can not) answer that from the nasa reports", re.I)
GATES = (0.65, 0.70, 0.72, 0.75)


def make_llm(generate_fn, cache, state):
    """Wrap the LLM call: identical prompts (same question, same passages) reuse an earlier answer instead of re-generating."""
    def llm(system, user):
        sha = hashlib.sha1((system + "\n" + user).encode("utf-8")).hexdigest()
        state["sha"] = sha
        if sha in cache:
            state["reused"], state["gen_s"] = True, cache[sha][1]
            return cache[sha][0]
        state["reused"], state["gen_s"] = False, None
        return generate_fn(system, user)
    return llm


def score_row(row, res, k):
    from generation.rag import cited_numbers
    gold = {g.strip() for g in row["gold_doc_id"].split(";") if g.strip()}
    answer = res["answer"]
    declined = bool(REFUSAL_RE.search(answer)) or res.get("declined_by_gate", False)
    nums = cited_numbers(answer)
    valid = [n for n in nums if 1 <= n <= len(res["chunks"])]
    cited_docs = [res["chunks"][n - 1]["doc_id"] for n in valid]
    return {
        "id": row["id"], "type": row["type"], "split": row["split"], "topic": row["topic"], "question": row["question"],
        "reference_answer": row["reference_answer"], "answerable": row["answerable"], "gold_doc_id": row["gold_doc_id"],
        "answer": answer, "declined": declined, "expected_decline": row["answerable"] == "no",
        "n_valid_cites": len(valid), "n_invalid_cites": len(nums) - len(valid),
        "gold_cite_precision": (sum(d in gold for d in cited_docs) / len(cited_docs)) if cited_docs and gold else None,
        "context_has_gold": any(c["doc_id"] in gold for c in res["chunks"]) if gold else None,
        "gate_sim": round(res["gate_sim"], 4), "retrieve_s": round(res["latency"]["retrieve"], 3),
        "generate_s": round(res["latency"]["generate"], 2), "prompt_sha": "", "reused": False,
        "contexts": [{"doc_id": c["doc_id"], "title": c["title"], "pages": f"{c['page_start']}-{c['page_end']}", "text": c["text"]}
                     for c in res["chunks"]],
    }


def summarize(recs):
    ans = [r for r in recs if not r["expected_decline"]]
    oos = [r for r in recs if r["expected_decline"]]
    answered = [r for r in ans if not r["declined"]]
    pct = lambda a, b: round(a / b, 3) if b else None
    s = {"n_answerable": len(ans), "n_out_of_scope": len(oos),
         "refusal_rate_on_out_of_scope (higher=better)": pct(sum(r["declined"] for r in oos), len(oos)),
         "false_refusal_rate_on_answerable (lower=better)": pct(sum(r["declined"] for r in ans), len(ans)),
         "answered_with_valid_citation": pct(sum(r["n_valid_cites"] > 0 for r in answered), len(answered)),
         "answered_with_invalid_citation": pct(sum(r["n_invalid_cites"] > 0 for r in answered), len(answered)),
         "gold_citation_precision (mean)": round(statistics.mean(p for p in (r["gold_cite_precision"] for r in answered) if p is not None), 3)
                                           if any(r["gold_cite_precision"] is not None for r in answered) else None,
         "context_has_gold": pct(sum(bool(r["context_has_gold"]) for r in ans), len(ans)),
         "generate_s_median": round(statistics.median(r["generate_s"] for r in recs if r["generate_s"]), 1) if any(r["generate_s"] for r in recs) else None,
         "generate_s_max": max((r["generate_s"] for r in recs), default=None),
         "answers_reused_from_earlier_run": sum(bool(r.get("reused")) for r in recs)}
    for t in sorted({r["type"] for r in ans}):
        grp = [r for r in ans if r["type"] == t]
        s[f"false_refusal [{t}]"] = pct(sum(r["declined"] for r in grp), len(grp))
    s["with_gate"] = [{"gate": g,
                       "out_of_scope_refused": pct(sum(r["declined"] or r["gate_sim"] < g for r in oos), len(oos)),
                       "answerable_refused": pct(sum(r["declined"] or r["gate_sim"] < g for r in ans), len(ans))} for g in GATES]
    return s


def print_summary(s):
    for k, v in s.items():
        if k != "with_gate":
            print(f"{k:55s} {v}")
    print("\nIf a dense-similarity gate were added on top (no re-run needed):")
    print(f"{'gate':>6} {'OOS refused':>13} {'answerable refused':>20}")
    for g in s["with_gate"]:
        print(f"{g['gate']:>6} {g['out_of_scope_refused']!s:>13} {g['answerable_refused']!s:>20}")


def main(a):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"answers_{a.tag}.jsonl"
    recs = [json.loads(l) for l in open(out, encoding="utf-8")] if out.exists() else []
    if not a.summary_only:
        with open(TESTSET, newline="", encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if a.split == "all" or r["split"] == a.split]
        if a.ids:
            requested = set(a.ids)
            available = {r["id"] for r in rows}
            unknown = requested - available
            if unknown:
                sys.exit(f"Unknown question IDs for split {a.split}: {', '.join(sorted(unknown))}")
            rows = [r for r in rows if r["id"] in requested]
        todo = [r for r in rows if r["id"] not in {x["id"] for x in recs}]
        if a.limit:
            todo = todo[:a.limit]
        if todo:
            from dotenv import load_dotenv
            load_dotenv()
            from generation.llm import generate
            from generation.rag import answer_question
            from retrieval.hybrid import build
            retriever = build(a.retriever, chunks=a.chunks, model=a.model, reranker_model=a.reranker, rerank_top=a.rerank_top)
            cache = {}
            if a.reuse_from:
                src = OUT_DIR / f"answers_{a.reuse_from}.jsonl"
                for l in open(src, encoding="utf-8"):
                    r0 = json.loads(l)
                    if r0.get("prompt_sha") and not r0["declined"]:
                        cache[r0["prompt_sha"]] = (r0["answer"], r0["generate_s"])
                print(f"Loaded {len(cache)} reusable answers from {src.name}")
            state = {}
            llm = make_llm(lambda s_, u: generate(s_, u, provider=a.provider, model=a.llm_model), cache, state)
            for i, row in enumerate(todo, 1):
                print(f"[{i}/{len(todo)}] {row['id']} {row['question'][:70]}", flush=True)
                res = answer_question(row["question"], retriever, llm, k=a.k, min_sim=a.min_sim)
                rec = score_row(row, res, a.k)
                rec["prompt_sha"] = state.get("sha", "")
                if state.get("reused"):
                    rec["reused"], rec["generate_s"] = True, state["gen_s"]
                recs.append(rec)
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"     declined={rec['declined']} cites={rec['n_valid_cites']} generate={rec['generate_s']}s", flush=True)
    if not recs:
        sys.exit("No answers yet.")
    summary = summarize(recs)
    summary["config"] = {"tag": a.tag, "retriever": a.retriever, "k": a.k, "provider": a.provider, "llm_model": a.llm_model,
                         "min_sim": a.min_sim, "split": a.split, "n_done": len(recs)}
    json.dump(summary, open(OUT_DIR / f"answers_{a.tag}_summary.json", "w"), indent=1)
    print(f"\n=== Answer metrics: {a.tag} ({len(recs)} questions) ===")
    print_summary(summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="hybrid_llama")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--retriever", default="hybrid", choices=["dense", "hybrid", "hybrid_rerank"])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--provider", default="ollama", choices=["anthropic", "ollama"])
    ap.add_argument("--llm-model", default="llama3.1:8b")
    ap.add_argument("--min-sim", type=float, default=DEFAULT_MIN_SIM)
    ap.add_argument("--chunks", default="data/processed/chunks_400.jsonl")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--rerank-top", type=int, default=20)
    ap.add_argument("--reuse-from", default="", help="tag of an earlier run: questions whose prompt is identical reuse that answer")
    ap.add_argument("--ids", nargs="+", help="only evaluate these question IDs")
    ap.add_argument("--limit", type=int, default=0, help="only answer this many new questions (for a trial run)")
    ap.add_argument("--summary-only", action="store_true")
    main(ap.parse_args())