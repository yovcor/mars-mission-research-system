"""
Debug helper: show where a glued word ("arenot") comes from, comparing PyMuPDF's raw output modes.

Usage:
    python src/ingestion/diag_glue.py <doc_id> <page> <text near the problem>
Example:
    python src/ingestion/diag_glue.py SP-2009-566-ADD 170 specialty
"""
import sys

import pandas as pd
import pymupdf

doc_id, page_no, needle = sys.argv[1], int(sys.argv[2]), sys.argv[3]
df = pd.read_csv("data/sources.csv", dtype=str)
row = df[df["id"] == doc_id].iloc[0]
page = pymupdf.open("data/raw/" + row["pdf_file"])[page_no - 1]


def ctx(t):
    i = t.find(needle)
    return repr(t[max(0, i - 120): i + 40]) if i >= 0 else "NOT FOUND"


print("text   :", ctx(page.get_text("text")))
print("blocks :", ctx(" ".join(b[4] for b in page.get_text("blocks"))))
print("words  :", ctx(" ".join(w[4] for w in page.get_text("words"))))

lines = []
for b in page.get_text("rawdict")["blocks"]:
    if b.get("type") != 0:
        continue
    for ln in b["lines"]:
        chars = [c for s in ln["spans"] for c in s["chars"]]
        lines.append(("".join(c["c"] for c in chars), ln["bbox"], len(ln["spans"])))

print("\nrawdict lines around the match (index, #spans, bbox, text tail):")
for i, (t, bb, ns) in enumerate(lines):
    if needle in t:
        for j in range(max(0, i - 2), min(len(lines), i + 2)):
            tj, bj, nj = lines[j]
            print(j, nj, [round(v) for v in bj], repr(tj[-110:]))
        break
else:
    print("needle not found in any rawdict line")

# ---- trace through the extract_text.py pipeline, stage by stage (ascii() shows invisible characters) ----
import json

import extract_text as ET

print("\npipeline stages (invisible characters would show up as \\u escapes):")
for text, in_band, edge in ET.page_blocks(page):
    if needle in text:
        i = text.find(needle)
        print("page_blocks :", ascii(text[max(0, i - 120): i + 40]))
        cleaned = ET.clean_block(text)
        j = cleaned.find(needle)
        print("clean_block :", ascii(cleaned[max(0, j - 120): j + 40]))
        break
else:
    print("needle not found in page_blocks output")

try:
    with open("data/processed/pages.jsonl", encoding="utf-8") as f:
        for ln in f:
            rec = json.loads(ln)
            if rec["doc_id"] == doc_id and rec["page"] == page_no:
                t = rec["text"]
                k = t.find(needle)
                print("pages.jsonl :", ascii(t[max(0, k - 120): k + 40]) if k >= 0 else "needle not in saved page")
                break
        else:
            print("page not found in pages.jsonl")
except FileNotFoundError:
    print("data/processed/pages.jsonl not found")