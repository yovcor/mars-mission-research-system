"""
Write a readable review file of the answers from an eval_answers run.

Usage:
    python src/evaluation/show_answers.py hybrid_llama
Then open data/eval/results/answers_hybrid_llama.txt in VS Code (Alt+Z for word wrap).
For every question: your reference answer, the system's answer, which passages were cited (document, pages) and whether a gold document was in the context.
"""
import json
import re
import sys
from pathlib import Path

tag = sys.argv[1] if len(sys.argv) > 1 else "hybrid_llama"
src = Path(f"data/eval/results/answers_{tag}.jsonl")
dst = Path(f"data/eval/results/answers_{tag}.txt")
recs = [json.loads(l) for l in open(src, encoding="utf-8")]
with open(dst, "w", encoding="utf-8") as f:
    for r in recs:
        f.write(f"=== {r['id']} [{r['type']}] declined={r['declined']} expected_decline={r['expected_decline']} "
                f"context_has_gold={r['context_has_gold']} gate_sim={r['gate_sim']} generate={r['generate_s']}s\n")
        f.write(f"Q:   {r['question']}\n")
        f.write(f"REF: {r['reference_answer']}\n")
        f.write(f"ANS: {r['answer']}\n")
        nums = sorted({int(n) for g in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", r["answer"]) for n in re.split(r"\s*,\s*", g)})
        f.write("CITED:\n")
        for n in nums:
            if 1 <= n <= len(r["contexts"]):
                c = r["contexts"][n - 1]
                f.write(f"  [{n}] {c['doc_id']} pp.{c['pages']} | {c['title'][:70]}\n")
            else:
                f.write(f"  [{n}] INVALID: only {len(r['contexts'])} passages were given\n")
        f.write("CONTEXT DOCS: " + "; ".join(f"[{i}] {c['doc_id']} pp.{c['pages']}" for i, c in enumerate(r["contexts"], 1)) + "\n\n")
print(f"Wrote {dst} ({len(recs)} questions)")