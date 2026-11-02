"""
Phase 1 review helper: remove rejected reports from the corpus.

Usage:
    python src/ingestion/prune_corpus.py --auto-scanned     # also drop everything flagged likely_scanned
    python src/ingestion/prune_corpus.py                    # only drop IDs listed in data/drop_ids.txt

data/drop_ids.txt: one NTRS id per line (lines starting with # are ignored).
Rejected PDFs are moved to data/rejected/ (not deleted), and sources.csv is rewritten.
Do NOT re-run download_ntrs.py after pruning, or it may fetch rejected reports again.
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
REJ = Path("data/rejected")
SRC = Path("data/sources.csv")
QC = Path("data/corpus_qc.csv")
DROP = Path("data/drop_ids.txt")

ap = argparse.ArgumentParser()
ap.add_argument("--auto-scanned", action="store_true")
ap.add_argument("--auto-onepage", action="store_true")
ap.add_argument("--auto-dupes", action="store_true")
args = ap.parse_args()

df = pd.read_csv(SRC, dtype=str)
drop = set()
if DROP.exists():
    for line in DROP.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            drop.add(line)
if args.auto_scanned and QC.exists():
    qc = pd.read_csv(QC, dtype=str)
    drop |= set(qc.loc[qc["flag"].isin(["likely_scanned", "missing_file"]) | qc["flag"].str.startswith("error", na=False), "id"])
if args.auto_onepage and QC.exists():
    qc = pd.read_csv(QC, dtype=str)
    drop |= set(qc.loc[qc["pages"].astype(int) <= 1, "id"])
if args.auto_dupes and QC.exists():
    qc = pd.read_csv(QC, dtype=str)[["id", "pages"]]
    d = df.merge(qc, on="id")
    d["pages"] = d["pages"].astype(int)
    d["t"] = d["title"].str.lower().str.strip()
    d = d.sort_values("pages", ascending=False)
    drop |= set(d[d.duplicated("t", keep="first")]["id"])

REJ.mkdir(parents=True, exist_ok=True)
to_drop = df[df["id"].isin(drop)]
for _, r in to_drop.iterrows():
    p = RAW / r["pdf_file"]
    if p.exists():
        shutil.move(str(p), REJ / p.name)

df[~df["id"].isin(drop)].to_csv(SRC, index=False)
print(f"Dropped {len(to_drop)} reports; {len(df) - len(to_drop)} remain.")
print("Re-run qc_corpus.py to refresh data/corpus_qc.csv.")

