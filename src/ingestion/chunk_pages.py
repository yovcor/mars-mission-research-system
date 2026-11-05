"""
Phase 3: turn data/processed/pages.jsonl into retrieval chunks.

Usage:
    python src/ingestion/chunk_pages.py --target-tokens 400 --overlap 60
    python src/ingestion/chunk_pages.py --target-tokens 800 --overlap 120

Output: data/processed/chunks_<target>.jsonl  (+ chunk_sample_<target>.txt to eyeball)

What it does:
  1. Keeps only documents that are still listed in data/sources.csv (so pruning needs no re-extraction).
  2. Splits each page into paragraphs, glues short headings onto the paragraph that follows them.
  3. Drops noise: paragraphs that are mostly symbols/numbers (chart ticks, OCR junk) or tiny.
  4. Packs paragraphs into chunks of ~target tokens with overlap, never splitting a paragraph unless it is
     longer than the target. Chunks can cross page boundaries; each records page_start and page_end.
Tokens are approximated as characters / 4.
"""
import argparse
import json
import random
import re
import statistics
from pathlib import Path

import pandas as pd

PAGES = Path("data/processed/pages.jsonl")
SRC = Path("data/sources.csv")
OUT_DIR = Path("data/processed")

MIN_ALPHA = 0.5       # paragraphs with <50% letters (among non-space chars) are treated as noise
MIN_PAR_CHARS = 30
MIN_CHUNK_TOKENS = 50
JUNK_CHARS = set("~\\|^`·_<>{}")   # OCR/graphics debris
MAX_JUNK = 0.04
MAX_PAGE_GAP = 3      # never build a chunk across a gap of more than 3 pages


def tok(text):
    return max(1, len(text) // 4)


def alpha_ratio(text):
    chars = [c for c in text if not c.isspace()]
    return sum(c.isalpha() for c in chars) / len(chars) if chars else 0.0


def junk_ratio(text):
    chars = [c for c in text if not c.isspace()]
    return sum(c in JUNK_CHARS for c in chars) / len(chars) if chars else 0.0


def is_heading(p):
    return len(p) < 100 and len(p.split()) <= 14 and not p.rstrip().endswith((".", "!", "?", ":", ";", ")"))


def split_long(par, target):
    """Split a paragraph longer than the target at sentence boundaries."""
    if tok(par) <= target:
        return [par]
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\u201c\"(])", par)
    out, cur = [], ""
    for s in sentences:
        if cur and tok(cur + " " + s) > target:
            out.append(cur)
            cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        out.append(cur)
    # a "sentence" with no punctuation (lists, run-on text) can still be huge: hard-split it on spaces
    final = []
    for piece in out:
        if tok(piece) <= target * 1.25:
            final.append(piece)
            continue
        words, buf = piece.split(" "), ""
        for w in words:
            if buf and tok(buf + " " + w) > target:
                final.append(buf)
                buf = w
            else:
                buf = (buf + " " + w).strip()
        if buf:
            final.append(buf)
    return final


def build_units(pages, target, stats):
    units, pending, pending_page = [], "", None
    for page, text in pages:
        for p in (x.strip() for x in text.split("\n\n")):
            if not p:
                continue
            if pending:
                p, page_of = pending + " " + p, pending_page
                pending, pending_page = "", None
            else:
                page_of = page
            if is_heading(p) and alpha_ratio(p) >= MIN_ALPHA:
                pending, pending_page = p, page_of
                continue
            if len(p) < MIN_PAR_CHARS or alpha_ratio(p) < MIN_ALPHA or (len(p) < 400 and junk_ratio(p) > MAX_JUNK):
                stats["dropped_paragraphs"] += 1
                ex = stats["examples"]
                if len(ex) < 40:
                    ex.append(p)
                elif random.random() < 40 / stats["dropped_paragraphs"]:
                    ex[random.randrange(40)] = p
                continue
            for piece in split_long(p, target):
                units.append((page_of, piece))
    return units


def chunk_doc(units, target, overlap):
    chunks, cur, cur_tok, fresh = [], [], 0, 0

    def emit():
        text = "\n\n".join(u[1] for u in cur)
        if tok(text) >= MIN_CHUNK_TOKENS:
            pgs = [u[0] for u in cur]
            chunks.append((min(pgs), max(pgs), text))

    for unit in units:
        t = tok(unit[1])
        if cur and unit[0] - cur[-1][0] > MAX_PAGE_GAP:
            emit()
            cur, cur_tok, fresh = [], 0, 0
        if cur and cur_tok + t > target:
            emit()
            keep, acc = [], 0
            for u in reversed(cur):
                if acc + tok(u[1]) > overlap:
                    break
                keep.insert(0, u)
                acc += tok(u[1])
            cur, cur_tok, fresh = keep, acc, 0
        cur.append(unit)
        cur_tok += t
        fresh += 1
    if cur and fresh:
        emit()
    return chunks


def main(target, overlap):
    src = pd.read_csv(SRC, dtype=str).fillna("")
    meta = {r["id"]: r for _, r in src.iterrows()}
    pages_by_doc = {}
    with open(PAGES, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            did = str(r["doc_id"])
            if did in meta:
                pages_by_doc.setdefault(did, []).append((r["page"], r["text"]))

    stats = {"dropped_paragraphs": 0, "examples": []}
    out_path = OUT_DIR / f"chunks_{target}.jsonl"
    all_chunks = []
    for did, pages in pages_by_doc.items():
        pages.sort()
        units = build_units(pages, target, stats)
        for i, (p0, p1, text) in enumerate(chunk_doc(units, target, overlap)):
            m = meta[did]
            all_chunks.append({
                "chunk_id": f"{did}::{i:04d}", "doc_id": did, "title": m["title"], "year": m["year"],
                "topic": m["topic"], "page_start": p0, "page_end": p1, "text": text,
                "approx_tokens": tok(text), "ntrs_url": m["ntrs_url"],
            })

    with open(out_path, "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    toks = [c["approx_tokens"] for c in all_chunks]
    print(f"Documents chunked: {len(pages_by_doc)} of {len(meta)} in sources.csv")
    print(f"Chunks: {len(all_chunks)}   Noise paragraphs dropped: {stats['dropped_paragraphs']}")
    if toks:
        q = statistics.quantiles(toks, n=10)
        print(f"Tokens per chunk: median {statistics.median(toks):.0f}, p10 {q[0]:.0f}, p90 {q[-1]:.0f}, max {max(toks)}")
        print("Chunks per topic:", pd.Series([c["topic"] for c in all_chunks]).value_counts().to_dict())
    step = max(1, len(all_chunks) // 5)
    with open(OUT_DIR / f"chunk_sample_{target}.txt", "w", encoding="utf-8") as f:
        for c in all_chunks[::step][:5]:
            f.write(f"=== {c['chunk_id']} | pp. {c['page_start']}-{c['page_end']} | {c['approx_tokens']} tok ===\n{c['text']}\n\n")
    with open(OUT_DIR / "dropped_sample.txt", "w", encoding="utf-8") as f:
        f.write("\n\n---\n\n".join(stats["examples"]))
    print(f"Saved {out_path}, chunk_sample_{target}.txt and dropped_sample.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-tokens", type=int, default=400)
    ap.add_argument("--overlap", type=int, default=60)
    a = ap.parse_args()
    main(a.target_tokens, a.overlap)