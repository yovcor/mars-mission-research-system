"""
Phase 6c: measure retrieval quality on the test set (no LLM needed).

Usage:
    python src/evaluation/eval_retrieval.py --tag baseline
    python src/evaluation/eval_retrieval.py --tag baseline --split all --k 10
    python src/evaluation/eval_retrieval.py --tag hybrid --retriever hybrid
    python src/evaluation/eval_retrieval.py --tag hybrid_rerank --retriever hybrid_rerank --inspect-misses

Metrics (answerable questions only):
  doc_hit@k   : a retrieved chunk comes from a gold document
  page_hit@k  : (single_fact only) a retrieved chunk is from the gold document AND its pages overlap the gold pages
  MRR         : mean of 1/rank of the first gold-document chunk (0 if none in top k)
For out-of-scope questions it shows how high the top similarity gets, and a threshold table for a refusal gate.
Outputs: data/eval/results/retrieval_<tag>.csv (per question) and retrieval_<tag>.json (summary).
"""
import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TESTSET = Path("data/eval/testset.csv")
OUT_DIR = Path("data/eval/results")
KS = (1, 3, 5, 10)
THRESHOLDS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)


def pages_overlap(r, row):
    try:
        gs, ge = int(row["gold_page_start"]), int(row["gold_page_end"])
    except ValueError:
        return False
    return not (r["page_end"] < gs or r["page_start"] > ge)


def evaluate(rows, retriever, k):
    results = []
    for row in rows:
        t0 = time.time()
        hits = retriever.search(row["question"], k=k)
        latency = time.time() - t0
        gold = {g.strip() for g in row["gold_doc_id"].split(";") if g.strip()}
        doc_rank = next((i for i, h in enumerate(hits, 1) if h["doc_id"] in gold), None)
        page_rank = None
        if row["type"] == "single_fact":
            page_rank = next((i for i, h in enumerate(hits, 1) if h["doc_id"] in gold and pages_overlap(h, row)), None)
        results.append({
            "id": row["id"], "type": row["type"], "topic": row["topic"], "split": row["split"], "question": row["question"],
            "answerable": row["answerable"], "gold_doc_id": row["gold_doc_id"], "doc_rank": doc_rank, "page_rank": page_rank,
            "top1_sim": round(hits[0].get("gate_sim", hits[0]["similarity"]), 3) if hits else 0.0,
            "top1_score": round(hits[0]["similarity"], 3) if hits else 0.0,
            "top1_doc": hits[0]["doc_id"] if hits else "", "top1_title": hits[0]["title"][:70] if hits else "",
            "top1_pages": f"{hits[0]['page_start']}-{hits[0]['page_end']}" if hits else "",
            "latency_s": round(latency, 3),
        })
    return results


def rate(results, key, k):
    vals = [r for r in results if r[key] is not None or True]
    return sum(1 for r in vals if r[key] is not None and r[key] <= k) / len(vals) if vals else float("nan")


def summarize(results, ks):
    ans = [r for r in results if r["answerable"] == "yes"]
    oos = [r for r in results if r["answerable"] == "no"]
    s = {"n_answerable": len(ans), "n_out_of_scope": len(oos)}
    for k in ks:
        s[f"doc_hit@{k}"] = round(rate(ans, "doc_rank", k), 3) if ans else None
    sf = [r for r in ans if r["type"] == "single_fact"]
    for k in ks:
        s[f"page_hit@{k} (single_fact)"] = round(rate(sf, "page_rank", k), 3) if sf else None
    s["MRR (doc)"] = round(sum(1 / r["doc_rank"] for r in ans if r["doc_rank"]) / len(ans), 3) if ans else None
    for t in sorted({r["type"] for r in ans}):
        grp = [r for r in ans if r["type"] == t]
        s[f"doc_hit@5 [{t}]"] = round(rate(grp, "doc_rank", 5), 3)
    for t in sorted({r["topic"] for r in ans if r["topic"]}):
        grp = [r for r in ans if r["topic"] == t]
        s[f"doc_hit@5 [topic={t}] (n={len(grp)})"] = round(rate(grp, "doc_rank", 5), 3)
    lat = [r["latency_s"] for r in results]
    s["latency_median_s"] = round(statistics.median(lat), 3) if lat else None
    s["latency_max_s"] = round(max(lat), 3) if lat else None
    s["gate_table"] = [{
        "threshold": t,
        "out_of_scope_declined": round(sum(r["top1_sim"] < t for r in oos) / len(oos), 2) if oos else None,
        "answerable_wrongly_declined": round(sum(r["top1_sim"] < t for r in ans) / len(ans), 2) if ans else None,
    } for t in THRESHOLDS]
    s["best_gate"] = best_gate(ans, oos)
    return s


def best_gate(ans, oos):
    """Threshold on top-1 similarity that best separates out-of-scope from answerable (max of OOS declined minus answerable declined)."""
    if not ans or not oos:
        return None
    best = None
    for t in sorted({r["top1_sim"] for r in ans + oos}):
        o = sum(r["top1_sim"] < t for r in oos) / len(oos)
        a = sum(r["top1_sim"] < t for r in ans) / len(ans)
        if best is None or (o - a, -a) > (best["oos_declined"] - best["answerable_wrongly_declined"], -best["answerable_wrongly_declined"]):
            best = {"threshold": round(t, 3), "oos_declined": round(o, 2), "answerable_wrongly_declined": round(a, 2)}
    return best


def inspect_misses(results, rows, retriever, n=5):
    by_id = {r["id"]: r for r in rows}
    for r in [r for r in results if r["answerable"] == "yes" and r["doc_rank"] is None]:
        print(f"\n--- {r['id']} [{r['type']}] {r['question']}\n    gold docs: {r['gold_doc_id']}")
        for i, h in enumerate(retriever.search(r["question"], k=n), 1):
            snippet = h["text"][:260].replace("\n", " ")
            print(f"  [{i}] {h['doc_id']} | {h['title'][:60]} | pp.{h['page_start']}-{h['page_end']} | sim {h['similarity']:.3f}\n      {snippet}")


def main(a):
    with open(TESTSET, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if a.split == "all" or r["split"] == a.split]
    from retrieval.hybrid import build
    retriever = build(a.retriever, chunks=a.chunks, model=a.model, reranker_model=a.reranker, rerank_top=a.rerank_top)
    ks = [k for k in KS if k <= a.k]
    results = evaluate(rows, retriever, a.k)
    summary = summarize(results, ks)
    summary["config"] = {"retriever": a.retriever, "chunks": a.chunks, "model": a.model, "reranker": a.reranker, "rerank_top": a.rerank_top, "k": a.k, "split": a.split, "n_questions": len(rows)}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"retrieval_{a.tag}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    json.dump(summary, open(OUT_DIR / f"retrieval_{a.tag}.json", "w"), indent=1)

    print(f"\n=== Retrieval results: {a.tag} ({len(rows)} questions, split={a.split}) ===")
    for key, val in summary.items():
        if key in ("gate_table", "config", "best_gate"):
            continue
        print(f"{key:48s} {val}")
    print("\nRefusal gate on dense top-1 similarity (decline if below threshold):")
    print(f"{'threshold':>10} {'OOS declined':>14} {'answerable wrongly declined':>30}")
    for g in summary["gate_table"]:
        print(f"{g['threshold']:>10} {g['out_of_scope_declined']!s:>14} {g['answerable_wrongly_declined']!s:>30}")
    print(f"Best single threshold on this split: {summary['best_gate']}")
    print("\nOut-of-scope questions, highest top similarity first (these are the risky ones):")
    for r in sorted((r for r in results if r["answerable"] == "no"), key=lambda r: -r["top1_sim"]):
        print(f"  {r['top1_sim']:.3f}  {r['question'][:60]:60s} -> {r['top1_title']}")
    print("\nAnswerable questions with NO gold document in the top", a.k, "(first 15):")
    miss = [r for r in results if r["answerable"] == "yes" and r["doc_rank"] is None]
    for r in miss[:15]:
        print(f"  {r['id']} [{r['type']}] {r['question'][:80]}  (top1: {r['top1_title'][:40]})")
    if a.inspect_misses:
        inspect_misses(results, rows, retriever)
    print(f"\nSaved data/eval/results/retrieval_{a.tag}.csv and .json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--chunks", default="data/processed/chunks_400.jsonl")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--retriever", default="dense", choices=["dense", "hybrid", "hybrid_rerank"])
    ap.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L-6-v2", help="default is the fast MiniLM; BAAI/bge-reranker-base is slower (~22 s/query on CPU)")
    ap.add_argument("--rerank-top", type=int, default=20, help="how many fused candidates the re-ranker scores")
    ap.add_argument("--inspect-misses", action="store_true", help="print the top-5 chunks for every question with no gold document in the top k")
    main(ap.parse_args())