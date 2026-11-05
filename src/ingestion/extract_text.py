"""
Phase 2: extract clean text, page by page, from every PDF in data/sources.csv.

Usage:
    python src/ingestion/extract_text.py

Output: data/processed/pages.jsonl  (one JSON record per non-empty page)
Each record: doc_id, title, year, topic, page (1-based PDF page), text, n_chars, ntrs_url
Also writes data/processed/extract_report.csv with per-document stats.
"""
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
import pymupdf
from tqdm import tqdm

RAW = Path("data/raw")
SRC = Path("data/sources.csv")
OUT_DIR = Path("data/processed")
OUT = OUT_DIR / "pages.jsonl"
REPORT = OUT_DIR / "extract_report.csv"

BAND = 0.12          # top/bottom 12% of the page = header/footer zone
EDGE_BLOCKS = 2      # also treat the first/last 2 blocks of a page as header/footer candidates
REPEAT_SHARE = 0.25  # a header/footer line must repeat on >=25% of pages
MAX_HEADER_CHARS = 150   # banded headers/footers
MAX_EDGE_CHARS = 80      # first/last blocks outside the band must be even shorter
MIN_PAGE_CHARS = 40  # pages with less text than this are skipped
SPACE_GAP = 0.18     # gap (as a fraction of font size) that counts as a missing space


def norm(s):
    """Normalise a block so 'Page 12' and 'Page 13' count as the same header."""
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", s.strip().lower()))


def clean_block(text):
    text = unicodedata.normalize("NFKC", text)          # ligatures (fi, fl) -> plain letters
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)       # re-join hyphenated words
    text = re.sub(r"\s*\n\s*", " ", text)               # line breaks inside a block -> space
    return re.sub(r"\s{2,}", " ", text).strip()


def line_text(line):
    """Join the characters of one line, inserting a space where the PDF leaves a gap but no space glyph."""
    out, prev = [], None
    for span in line["spans"]:
        size = span.get("size", 10) or 10
        for ch in span["chars"]:
            c = ch["c"]
            if prev is not None and c != " " and prev[0] != " ":
                if ch["bbox"][0] - prev[1] > SPACE_GAP * size:
                    out.append(" ")
            out.append(c)
            prev = (c, ch["bbox"][2])
    return "".join(out)


def page_blocks(page):
    h = page.rect.height
    raw = page.get_text("rawdict")["blocks"]
    blocks = []
    for b in raw:
        if b.get("type") != 0:
            continue
        text = "\n".join(line_text(l) for l in b["lines"]).strip()
        if not text:
            continue
        y0, y1 = b["bbox"][1], b["bbox"][3]
        in_band = y1 < BAND * h or y0 > (1 - BAND) * h
        blocks.append([text, in_band])
    for i, blk in enumerate(blocks):                      # first/last blocks count as candidates too
        if i < EDGE_BLOCKS or i >= len(blocks) - EDGE_BLOCKS:
            blk.append(True)
        else:
            blk.append(False)
    return blocks


def extract_doc(path):
    doc = pymupdf.open(path)
    pages = [page_blocks(p) for p in doc]
    n = len(pages)
    counts = Counter()
    for blocks in pages:
        for text, in_band, edge in blocks:
            if (in_band and len(text) <= MAX_HEADER_CHARS) or (edge and len(text) <= MAX_EDGE_CHARS):
                counts[norm(text)] += 1
    repeated = {k for k, c in counts.items() if n >= 6 and c / n >= REPEAT_SHARE}

    out = []
    for i, blocks in enumerate(pages, start=1):
        keep = []
        for text, in_band, edge in blocks:
            key = norm(text)
            candidate = in_band or edge
            if candidate and (key in repeated or (in_band and re.fullmatch(r"[#ivxlc\s.\-]*", key))) and len(text) <= MAX_HEADER_CHARS:
                continue  # repeated header/footer or bare page number
            cleaned = clean_block(text)
            if cleaned:
                keep.append(cleaned)
        page_text = "\n\n".join(keep)
        if len(page_text) >= MIN_PAGE_CHARS:
            out.append((i, page_text))
    return n, out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SRC, dtype=str).fillna("")
    stats = []
    with open(OUT, "w", encoding="utf-8") as f:
        for _, r in tqdm(df.iterrows(), total=len(df)):
            path = RAW / r["pdf_file"]
            if not path.exists():
                stats.append({"doc_id": r["id"], "pages": 0, "kept": 0, "chars": 0, "note": "missing"})
                continue
            try:
                n, pages = extract_doc(path)
            except Exception as e:
                stats.append({"doc_id": r["id"], "pages": 0, "kept": 0, "chars": 0, "note": f"error {e}"[:60]})
                continue
            chars = 0
            glued = 0
            for page_no, text in pages:
                chars += len(text)
                glued += len(re.findall(r"[A-Za-z]{25,}", text))
                f.write(json.dumps({
                    "doc_id": r["id"], "title": r["title"], "year": r["year"], "topic": r["topic"],
                    "page": page_no, "text": text, "n_chars": len(text), "ntrs_url": r["ntrs_url"],
                }, ensure_ascii=False) + "\n")
            stats.append({"doc_id": r["id"], "pages": n, "kept": len(pages), "chars": chars, "long_words": glued, "note": ""})

    rep = pd.DataFrame(stats)
    rep.to_csv(REPORT, index=False)
    print(f"\nDocuments: {len(rep)}   Pages kept: {rep['kept'].sum()} of {rep['pages'].sum()}")
    print(f"Total characters: {rep['chars'].sum():,}")
    print(f"Problems: {(rep['note'] != '').sum()}")
    if "long_words" in rep:
        print(f"Suspiciously long words (25+ letters, possible glued text): {int(rep['long_words'].sum())}")
    print(f"Saved {OUT} and {REPORT}")


if __name__ == "__main__":
    main()