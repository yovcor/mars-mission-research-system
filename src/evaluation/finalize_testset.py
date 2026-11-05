"""
Phase 6b: turn your reviewed data/eval/testset_draft.csv into the final data/eval/testset.csv.

Usage:
    python src/evaluation/finalize_testset.py

Rules:
  - only rows with keep = yes are used (put keep=yes on your hand-written rows too)
  - type is one of: single_fact, broad, out_of_scope
  - answerable = yes/no (out_of_scope rows must be 'no'); gold_doc_id may hold several ids separated by ';'
  - out_of_scope rows get the standard refusal as reference answer if you left it blank
  - 20% of every type is marked split=test (hold-out: don't tune against these); the rest is split=dev
Prints a report of problems to fix. Re-run as often as you like.
"""
import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

DRAFT = Path("data/eval/testset_draft.csv")
FINAL = Path("data/eval/testset.csv")
REFUSAL = "I can't answer that from the NASA reports in this collection."
TYPES = {"single_fact", "broad", "out_of_scope"}
OUT_FIELDS = ["id", "question", "reference_answer", "type", "answerable", "topic", "gold_doc_id", "gold_chunk_id",
              "gold_page_start", "gold_page_end", "split", "notes"]
BANNED = re.compile(r"\b(the passage|the text|the report|the document|the author|this passage|according to the)\b", re.I)


def norm(q):
    return re.sub(r"[^a-z0-9 ]", "", q.lower()).strip()


def main():
    with open(DRAFT, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("keep") or "").strip().lower() == "yes"]
    problems, seen, final = [], {}, []
    for r in rows:
        q = (r.get("question") or "").strip()
        tag = f"{r.get('id') or '(no id)'}: {q[:60]}"
        r["type"] = (r.get("type") or "").strip()
        r["answerable"] = (r.get("answerable") or "").strip().lower()
        if r["type"] not in TYPES:
            problems.append(f"{tag} -> type must be one of {sorted(TYPES)}")
        if r["answerable"] not in {"yes", "no"}:
            problems.append(f"{tag} -> answerable must be yes or no")
        if r["type"] == "out_of_scope" and r["answerable"] != "no":
            problems.append(f"{tag} -> out_of_scope rows must have answerable=no")
        if len(q) < 25:
            problems.append(f"{tag} -> question is very short")
        if BANNED.search(q):
            problems.append(f"{tag} -> refers to 'the passage/text/report': make it stand alone")
        if norm(q) in seen:
            problems.append(f"{tag} -> duplicate of {seen[norm(q)]}")
        seen[norm(q)] = r.get("id") or q[:30]
        if r["answerable"] == "yes" and not (r.get("gold_doc_id") or "").strip():
            problems.append(f"{tag} -> answerable row needs gold_doc_id")
        if r["answerable"] == "yes" and not (r.get("reference_answer") or "").strip():
            problems.append(f"{tag} -> missing reference_answer")
        if r["answerable"] == "no" and not (r.get("reference_answer") or "").strip():
            r["reference_answer"] = REFUSAL
        final.append(r)

    rng = random.Random(13)
    by_type = defaultdict(list)
    for r in final:
        by_type[r["type"]].append(r)
    for t, group in by_type.items():
        rng.shuffle(group)
        n_test = max(1, round(0.2 * len(group))) if len(group) >= 5 else 0
        for i, r in enumerate(group):
            r["split"] = "test" if i < n_test else "dev"

    final.sort(key=lambda r: (r["type"], r.get("topic") or ""))
    for i, r in enumerate(final, 1):
        r["id"] = f"Q{i:03d}"
    with open(FINAL, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=OUT_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(final)

    print(f"Kept rows: {len(final)}  ->  {FINAL}")
    print("By type :", dict(Counter(r["type"] for r in final)))
    print("By split:", dict(Counter(r["split"] for r in final)))
    print("By topic:", dict(Counter(r.get("topic") or "-" for r in final)))
    if problems:
        print(f"\n{len(problems)} problem(s) to fix in {DRAFT} (then re-run):")
        for p in problems:
            print(" -", p)
    else:
        print("\nNo problems found.")


if __name__ == "__main__":
    main()