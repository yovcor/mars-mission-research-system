"""
Phase 1 review helper: check every downloaded PDF and flag problems.

Usage:
    python src/ingestion/qc_corpus.py

Reads data/sources.csv, opens each PDF in data/raw/, and writes data/corpus_qc.csv with:
pages, avg characters per page, share of near-empty pages, and a flag.
"""
from pathlib import Path

import fitz  # PyMuPDF
import pandas as pd

RAW = Path("data/raw")
SRC = Path("data/sources.csv")
OUT = Path("data/corpus_qc.csv")

df = pd.read_csv(SRC, dtype=str)
rows = []
for _, r in df.iterrows():
    path = RAW / r["pdf_file"]
    pages, avg_chars, empty_share, flag = 0, 0.0, 1.0, "missing_file"
    if path.exists():
        try:
            doc = fitz.open(path)
            pages = len(doc)
            counts = [len(p.get_text().strip()) for p in doc]
            avg_chars = sum(counts) / max(pages, 1)
            empty_share = sum(c < 100 for c in counts) / max(pages, 1)
            if pages == 0:
                flag = "no_pages"
            elif avg_chars < 300 or empty_share > 0.5:
                flag = "likely_scanned"
            elif pages <= 3:
                flag = "very_short"
            elif pages > 400:
                flag = "very_long"
            else:
                flag = "ok"
        except Exception as e:
            flag = f"error: {e}"[:60]
    rows.append({"id": r["id"], "topic": r["topic"], "title": r["title"][:70],
                 "year": r["year"], "pages": pages, "avg_chars": round(avg_chars),
                 "empty_share": round(empty_share, 2), "flag": flag})

qc = pd.DataFrame(rows)
qc.to_csv(OUT, index=False)

print("\nReports per topic:")
print(qc["topic"].value_counts().to_string())
print("\nFlags:")
print(qc["flag"].value_counts().to_string())
print(f"\nTotal pages: {qc['pages'].sum()}")
print(f"\nDetails saved to {OUT}. Review the non-'ok' rows first.")