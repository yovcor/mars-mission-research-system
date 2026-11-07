"""Download exactly the PDFs listed in data/sources.csv (reproduces the corpus used in the evaluation)."""
import csv
import time
from pathlib import Path

import requests

RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (research project; mars-rag)"}

with open("data/sources.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

for i, r in enumerate(rows, 1):
    path = RAW / r["pdf_file"]
    if path.exists():
        continue
    try:
        resp = requests.get(r["pdf_url"], headers=HEADERS, timeout=180)
        resp.raise_for_status()
        if not resp.content.startswith(b"%PDF"):
            print("not a PDF:", r["id"])
            continue
        path.write_bytes(resp.content)
        print(f"[{i}/{len(rows)}] {r['id']}")
    except Exception as e:
        print("failed", r["id"], str(e)[:80])
    time.sleep(1)