"""
Phase 6e: judge answer quality with a local LLM (and let YOU check the judge on a sample).

Usage:
    python src/evaluation/judge_answers.py --tag rerank_llama --reset --limit 5   # trial (discards old judgements)
    python src/evaluation/judge_answers.py --tag rerank_llama               # judge everything not yet judged (resumable)
    python src/evaluation/judge_answers.py --tag rerank_llama --limit 5     # trial
    python src/evaluation/judge_answers.py --tag rerank_llama --agreement   # compare judge vs your manual grades

For each ANSWERED answerable question the judge gives:
  correctness  0 = wrong/missing, 1 = partly right, 2 = covers the key facts of your reference answer (judge says wrong / partial / correct)
  faithfulness the share of claims in the answer that are supported by the 4 passages the system saw
Wrongly refused answerable questions count as correctness 0. Out-of-scope questions are scored by eval_answers.py.
The judge is the same small model that wrote the answers, so it is biased: grade ~15 rows yourself in
data/eval/results/judge_<tag>.csv (column human_correctness, 0/1/2) and run --agreement to see how far to trust it.
Outputs: answers_<tag>_judged.jsonl, judge_<tag>.csv, answers_<tag>_judge_summary.json
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import requests

OUT_DIR = Path("data/eval/results")

CORRECT_PROMPT = """You are grading an answer to a question about human missions to Mars.

Question: {question}

Reference answer (the key facts that should be covered): {reference}

System answer: {answer}

Does the system answer cover the key facts of the reference answer without contradicting it?
- correct: it covers the key facts
- partial: it is partly right or misses important facts
- wrong: it is wrong, off-topic, or says it cannot answer
Ignore citation markers like [1]. First write a one-sentence reason, then the verdict.
Reply with JSON only, using exactly these two keys in this order: "reason" (your sentence) and "verdict" (exactly one of the words correct, partial, wrong)."""

FAITH_PROMPT = """You are checking whether an answer is supported by the passages it was written from.

Passages:
{passages}

Answer: {answer}

List each separate factual claim made in the answer. For each claim decide whether the passages state it or directly imply it.
Reply with JSON only, in this shape: a key "claims" holding a list; each list item has a key "claim" (the claim in a few words) and a key "supported" (true if the passages support it, otherwise false)."""

VERDICTS = {"correct": 2, "partial": 1, "wrong": 0}


def ask(prompt, model):
    r = requests.post("http://localhost:11434/api/chat", timeout=900, json={
        "model": model, "stream": False, "format": "json",
        "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 300},
        "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    try:
        return json.loads(r.json()["message"]["content"])
    except Exception:
        return None


def judge_one(rec, model, ask_fn=ask):
    out = {"id": rec["id"]}
    if rec["declined"]:
        out.update(correctness=0, correctness_reason="declined to answer", faithfulness=None, unsupported=[])
        return out
    c = ask_fn(CORRECT_PROMPT.format(question=rec["question"], reference=rec["reference_answer"], answer=rec["answer"]), model)
    verdict = str((c or {}).get("verdict", "")).strip().lower().strip(".")
    out["correctness"] = VERDICTS.get(verdict)          # None if the judge's output was unusable
    out["correctness_reason"] = str((c or {}).get("reason", "judge output unreadable"))
    passages = "\n\n".join(f"[{i}] {p['text']}" for i, p in enumerate(rec["contexts"], 1))
    f = ask_fn(FAITH_PROMPT.format(passages=passages, answer=rec["answer"]), model)
    claims = (f or {}).get("claims")
    if isinstance(claims, list) and claims and all(isinstance(x, dict) for x in claims):
        ok = [x.get("supported") in (True, "true", "True") for x in claims]
        out["faithfulness"] = round(sum(ok) / len(ok), 3)
        out["unsupported"] = [str(x.get("claim", "")) for x, good in zip(claims, ok) if not good]
    else:
        out["faithfulness"], out["unsupported"] = None, []
    return out


def summarize(judged):
    ans = [j for j in judged if j.get("correctness") is not None]
    faith = [j["faithfulness"] for j in judged if j.get("faithfulness") is not None]
    return {"n_judged": len(judged),
            "correctness_mean_0_to_2": round(statistics.mean(j["correctness"] for j in ans), 2) if ans else None,
            "share_fully_correct (score 2)": round(sum(j["correctness"] == 2 for j in ans) / len(ans), 3) if ans else None,
            "share_at_least_partly_correct (score >=1)": round(sum(j["correctness"] >= 1 for j in ans) / len(ans), 3) if ans else None,
            "faithfulness_mean": round(statistics.mean(faith), 3) if faith else None,
            "answers_with_an_unsupported_claim": round(sum(1 for j in judged if j.get("unsupported")) / len(judged), 3) if judged else None,
            "unreadable_correctness_judgements": sum(j.get("correctness") is None for j in judged),
            "unreadable_faithfulness_judgements": sum(j.get("faithfulness") is None and j.get("correctness_reason") != "declined to answer" for j in judged)}


def agreement(tag):
    path = OUT_DIR / f"judge_{tag}.csv"
    rows = [r for r in csv.DictReader(open(path, newline="", encoding="utf-8-sig")) if r["human_correctness"].strip() in ("0", "1", "2")]
    if not rows:
        sys.exit(f"Fill in human_correctness (0/1/2) for some rows of {path} first.")
    exact = sum(r["human_correctness"].strip() == r["judge_correctness"] for r in rows)
    within1 = sum(abs(int(r["human_correctness"]) - int(r["judge_correctness"])) <= 1 for r in rows if r["judge_correctness"] in ("0", "1", "2"))
    lenient = sum(int(r["judge_correctness"]) > int(r["human_correctness"]) for r in rows if r["judge_correctness"] in ("0", "1", "2"))
    print(f"{len(rows)} manually graded rows: exact agreement {exact}/{len(rows)}, within one point {within1}/{len(rows)}, "
          f"judge more generous than you in {lenient} rows")


def main(a):
    if a.agreement:
        return agreement(a.tag)
    recs = [json.loads(l) for l in open(OUT_DIR / f"answers_{a.tag}.jsonl", encoding="utf-8")]
    recs = [r for r in recs if not r["expected_decline"]]
    jpath = OUT_DIR / f"answers_{a.tag}_judged.jsonl"
    if a.reset:
        jpath.unlink(missing_ok=True)
    judged = [json.loads(l) for l in open(jpath, encoding="utf-8")] if jpath.exists() else []
    done = {j["id"] for j in judged}
    todo = [r for r in recs if r["id"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    for i, r in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {r['id']} {r['question'][:70]}", flush=True)
        j = judge_one(r, a.judge_model)
        judged.append(j)
        with open(jpath, "a", encoding="utf-8") as f:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
        print(f"     correctness={j['correctness']} faithfulness={j['faithfulness']}", flush=True)
    by_id = {r["id"]: r for r in recs}
    with open(OUT_DIR / f"judge_{a.tag}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "type", "question", "reference_answer", "answer", "judge_correctness", "judge_reason", "faithfulness",
                    "unsupported_claims", "human_correctness", "human_notes"])
        for j in judged:
            r = by_id[j["id"]]
            w.writerow([j["id"], r["type"], r["question"], r["reference_answer"], r["answer"], "" if j["correctness"] is None else j["correctness"],
                        j["correctness_reason"], "" if j["faithfulness"] is None else j["faithfulness"],
                        " | ".join(j.get("unsupported", [])), "", ""])
    s = summarize(judged)
    json.dump(s, open(OUT_DIR / f"answers_{a.tag}_judge_summary.json", "w"), indent=1)
    print(f"\n=== Judge summary: {a.tag} ===")
    for k, v in s.items():
        print(f"{k:50s} {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="rerank_llama")
    ap.add_argument("--judge-model", default="llama3.1:8b")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--agreement", action="store_true")
    ap.add_argument("--reset", action="store_true", help="throw away earlier judgements for this tag and start again")
    main(ap.parse_args())