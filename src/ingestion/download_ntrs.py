"""
Phase 1: download Mars-mission reports from the NASA Technical Reports Server (NTRS).

Usage:
    python src/ingestion/download_ntrs.py --inspect          # look at one raw API result first
    python src/ingestion/download_ntrs.py --per-topic 25     # real run
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path

import requests
from tqdm import tqdm

BASE = "https://ntrs.nasa.gov"
SEARCH_URL = f"{BASE}/api/citations/search"
RAW_DIR = Path("data/raw")
SOURCES_CSV = Path("data/sources.csv")
MAX_MB = 40          # skip huge PDFs
SLEEP = 1.0          # be polite to the server

# topic -> list of search queries
TOPICS = {
    "radiation": [
        "space radiation human Mars mission",
        "galactic cosmic rays crew exposure deep space",
    ],
    "life_support": [
        "environmental control and life support Mars transit",
        "closed loop water recovery life support long duration",
    ],
    "edl": [
    
        "Mars entry descent landing human scale payload",
        "supersonic retropropulsion Mars landing",
        "Mars precision landing hazard avoidance",
        "aerocapture Mars human mission",
    ],
    
    "propulsion": [
        "nuclear thermal propulsion Mars mission",
        "Mars transit vehicle in-space propulsion",
    ],
    "isru": [
        "in situ resource utilization Mars oxygen propellant",
    ],
    "human_health": [
        "human health performance Mars mission microgravity",
        "crew behavioral health long duration spaceflight",
        "bone loss muscle atrophy countermeasures long duration spaceflight",
        "cardiovascular deconditioning spaceflight crew",
        "Human Research Program evidence report risk",
    ],
    "architecture": [
        "Mars design reference architecture human exploration",
        "human Mars mission architecture study",
        "NASA-SP-2009-566 Mars Design Reference Architecture 5.0",
        "Mars Design Reference Architecture 5.0 addendum",
    ],
    "surface_systems": [
        "Mars surface power habitat human exploration",
    ],
}

FIELDS = ["id", "title", "year", "topic", "query", "ntrs_url", "pdf_url", "pdf_file", "size_mb","copyright"]


def search(query, size=50, offset=0):
    body = {"q": query, "page": {"size": size, "from": offset}}
    r = requests.post(SEARCH_URL, json=body, timeout=60)
    r.raise_for_status()
    return r.json()


def get_pdf_url(result):
    for d in result.get("downloads", []) or []:
        links = d.get("links", {}) or {}
        pdf = links.get("pdf")
        if pdf:
            return pdf if pdf.startswith("http") else BASE + pdf
    return None


def get_year(result):
    for pub in result.get("publications", []) or []:
        date = pub.get("publicationDate")
        if date:
            return date[:4]
    date = result.get("distributionDate") or result.get("created") or ""
    return date[:4]


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s)[:80]


def load_seen():
    seen = {}
    if SOURCES_CSV.exists():
        with open(SOURCES_CSV, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                seen[row["id"]] = row
    return seen


def inspect():
    data = search("Mars design reference architecture", size=3)
    print("Top-level keys:", list(data.keys()))
    results = data.get("results", [])
    print("Results returned:", len(results))
    if results:
        print("Result keys:", list(results[0].keys()))
        print(json.dumps({k: results[0].get(k) for k in
      ("id", "title", "distribution", "downloadsAvailable", "downloads", "publications")}, indent=2))


def main(per_topic):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    seen = load_seen()
    rejected = {p.name.split("_")[0] for p in Path("data/rejected").glob("*.pdf")}
    new_file = not SOURCES_CSV.exists()
    with open(SOURCES_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()

        for topic, queries in TOPICS.items():
            got = sum(1 for r in seen.values() if r["topic"] == topic)
            print(f"\n== {topic} (have {got}/{per_topic}) ==")
            for q in queries:
                if got >= per_topic:
                    break
                try:
                    data = search(q)
                except Exception as e:
                    print(f"  search failed for '{q}': {e}")
                    continue
                for res in tqdm(data.get("results", []), desc=q[:40]):
                    if got >= per_topic:
                        break
                    rid = str(res.get("id"))
                    if rid in seen:
                        continue
                    if rid in rejected:
                        continue
                    if res.get("distribution") != "PUBLIC":
                        continue
                    pdf_url = get_pdf_url(res)
                    if not pdf_url:
                        continue
                    path = RAW_DIR / f"{rid}_{safe_name(res.get('title', ''))}.pdf"
                    try:
                        resp = requests.get(pdf_url, timeout=120)
                        resp.raise_for_status()
                        size_mb = len(resp.content) / 1e6
                        if size_mb > MAX_MB or not resp.content.startswith(b"%PDF"):
                            continue
                        path.write_bytes(resp.content)
                    except Exception as e:
                        print(f"  download failed {rid}: {e}")
                        continue
                    row = {
                        "id": rid,
                        "title": res.get("title", ""),
                        "year": get_year(res),
                        "topic": topic,
                        "query": q,
                        "ntrs_url": f"{BASE}/citations/{rid}",
                        "pdf_url": pdf_url,
                        "pdf_file": path.name,
                        "size_mb": round(size_mb, 2),
                        "copyright": (res.get("copyright") or {}).get("determinationType", ""),
                    }
                    writer.writerow(row)
                    f.flush()
                    seen[rid] = row
                    got += 1
                    time.sleep(SLEEP)
    print(f"\nDone. {len(seen)} reports in {SOURCES_CSV}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--per-topic", type=int, default=25)
    args = ap.parse_args()
    inspect() if args.inspect else main(args.per_topic)