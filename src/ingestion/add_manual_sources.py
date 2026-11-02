"""
Phase 1 helper: add reports that the NTRS search didn't return (e.g. the full DRA 5.0 documents).

Usage:
    python src/ingestion/add_manual_sources.py

Downloads each PDF into data/raw/ and appends a row to data/sources.csv.
Safe to re-run: reports already in sources.csv are skipped.
"""
import csv
from pathlib import Path

import requests

RAW = Path("data/raw")
SRC = Path("data/sources.csv")
FIELDS = ["id", "title", "year", "topic", "query", "ntrs_url", "pdf_url", "pdf_file", "size_mb", "copyright"]
HEADERS = {"User-Agent": "Mozilla/5.0 (research project; mars-rag)"}

MANUAL = [
    {
        "id": "SP-2009-566",
        "title": "Human Exploration of Mars Design Reference Architecture 5.0 (NASA/SP-2009-566)",
        "year": "2009",
        "topic": "architecture",
        "url": "https://www.nasa.gov/pdf/373665main_NASA-SP-2009-566.pdf",
    },
    {
        "id": "SP-2009-566-ADD",
        "title": "Human Exploration of Mars Design Reference Architecture 5.0, Addendum (NASA/SP-2009-566-ADD)",
        "year": "2009",
        "topic": "architecture",
        "url": "https://www.nasa.gov/pdf/373667main_NASA-SP-2009-566-ADD.pdf",
    },
]

RAW.mkdir(parents=True, exist_ok=True)
have = set()
if SRC.exists():
    with open(SRC, newline="", encoding="utf-8") as f:
        have = {r["id"] for r in csv.DictReader(f)}

with open(SRC, "a", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    for m in MANUAL:
        if m["id"] in have:
            print("already have", m["id"])
            continue
        try:
            r = requests.get(m["url"], headers=HEADERS, timeout=180)
            r.raise_for_status()
            if not r.content.startswith(b"%PDF"):
                print("not a PDF, skipping", m["id"], "- download it in a browser instead")
                continue
        except Exception as e:
            print("download failed", m["id"], e)
            continue
        name = f"{m['id']}_{m['title'][:40].replace(' ', '_').replace('/', '-')}.pdf"
        name = "".join(c for c in name if c.isalnum() or c in "_-.")
        (RAW / name).write_bytes(r.content)
        w.writerow({"id": m["id"], "title": m["title"], "year": m["year"], "topic": m["topic"],
                    "query": "manual", "ntrs_url": m["url"], "pdf_url": m["url"], "pdf_file": name,
                    "size_mb": round(len(r.content) / 1e6, 2), "copyright": "NASA_public_work"})
        print("added", m["id"], name)