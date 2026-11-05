"""
Phase 6a: draft single-fact test questions from randomly sampled chunks, using a local Ollama model.
YOU then review every row (keep / fix / delete). Drafts are a starting point, not ground truth.

Usage:
    python src/evaluation/draft_testset.py --n 60
    python src/evaluation/draft_testset.py --n 60 --model llama3.1:8b --seed 7

Output: data/eval/testset_draft.csv   (resumable: re-run it and it continues where it stopped)
Open it in Excel / VS Code. Columns you must fill or check: question, reference_answer, keep.
"""
import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import requests

CHUNKS = Path("data/processed/chunks_400.jsonl")
OUT = Path("data/eval/testset_draft.csv")
FIELDS = ["id", "question", "reference_answer", "type", "answerable", "topic", "gold_doc_id", "gold_chunk_id",
          "gold_page_start", "gold_page_end", "keep", "notes", "source_text"]

SYSTEM = ("You write evaluation questions for a search system over NASA technical reports about human missions to Mars. "
          'Reply with JSON only, in the form {"question": "...", "answer": "..."}.')

USER = """Passage:
{text}

Write ONE specific, self-contained question that this passage answers.
Rules:
- Never mention "the passage", "the text", "the report", "the author" or "the document".
- Include enough context (the mission, system or technology) that the question makes sense on its own.
- Prefer questions about concrete facts, numbers, reasons or comparisons.
- The answer must be 1-3 sentences and use only information stated in the passage."""


def good_chunk(c):
    t = c["text"]
    letters = sum(ch.isalpha() for ch in t) / max(1, len(t.replace(" ", "").replace("\n", "")))
    return (c["approx_tokens"] >= 250 and letters >= 0.75 and t.count("....") == 0
            and not re.search(r"[~\\|^`]{2,}", t))


def sample_chunks(n, seed):
    rng = random.Random(seed)
    by_topic = defaultdict(list)
    for line in open(CHUNKS, encoding="utf-8"):
        c = json.loads(line)
        if good_chunk(c):
            by_topic[c["topic"]].append(c)
    topics = sorted(by_topic)
    for t in topics:
        rng.shuffle(by_topic[t])
    picked, per_doc = [], defaultdict(int)
    while len(picked) < n and any(by_topic.values()):
        for t in topics:                              # round-robin over topics for balance
            while by_topic[t]:
                c = by_topic[t].pop()
                if per_doc[c["doc_id"]] < 2:           # at most 2 questions per document
                    per_doc[c["doc_id"]] += 1
                    picked.append(c)
                    break
            if len(picked) >= n:
                break
    return picked


def draft_qa(text, model):
    for _ in range(2):
        try:
            r = requests.post("http://localhost:11434/api/chat", timeout=900, json={
                "model": model, "stream": False, "format": "json",
                "options": {"temperature": 0.3, "num_ctx": 4096},
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER.format(text=text)}],
            })
            r.raise_for_status()
            d = json.loads(r.json()["message"]["content"])
            q, a = str(d.get("question", "")).strip(), str(d.get("answer", "")).strip()
            if q and a:
                return q, a
        except Exception as e:
            print("   retry after error:", str(e)[:80])
    return None


def main(n, model, seed):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        with open(OUT, newline="", encoding="utf-8") as f:
            done = {r["gold_chunk_id"] for r in csv.DictReader(f)}
    new_file = not OUT.exists()
    chunks = sample_chunks(n, seed)
    with open(OUT, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        next_id = len(done) + 1
        for i, c in enumerate(chunks, 1):
            if c["chunk_id"] in done:
                continue
            print(f"[{i}/{len(chunks)}] {c['chunk_id']} ({c['topic']})")
            qa = draft_qa(c["text"], model)
            if not qa:
                continue
            w.writerow({"id": f"S{next_id:03d}", "question": qa[0], "reference_answer": qa[1], "type": "single_fact",
                        "answerable": "yes", "topic": c["topic"], "gold_doc_id": c["doc_id"], "gold_chunk_id": c["chunk_id"],
                        "gold_page_start": c["page_start"], "gold_page_end": c["page_end"], "keep": "", "notes": "",
                        "source_text": c["text"]})
            f.flush()
            next_id += 1
    print(f"\nDone. Review {OUT}: set keep=yes for good rows, fix or delete the rest.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--model", default="llama3.1:8b")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    main(a.n, a.model, a.seed)