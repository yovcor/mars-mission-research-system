"""
Phase 4: embed chunks and store them in a local Chroma database.

Usage:
    python src/retrieval/build_index.py --chunks data/processed/chunks_400.jsonl
    python src/retrieval/build_index.py --chunks data/processed/chunks_800.jsonl --model BAAI/bge-base-en-v1.5

Creates (or rebuilds) a collection named mars_<chunk file stem>_<model short name> in ./chroma_db
Note: bge-small/bge-base accept at most 512 tokens, so use the 400-token chunks with them.
"""
import argparse
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DB_PATH = "chroma_db"
BATCH = 128


def collection_name(chunks_path, model):
    short = model.split("/")[-1].replace(".", "-")
    return f"mars_{Path(chunks_path).stem}_{short}"[:63]


def main(chunks_path, model_name):
    chunks = [json.loads(l) for l in open(chunks_path, encoding="utf-8")]
    print(f"{len(chunks)} chunks from {chunks_path}")

    model = SentenceTransformer(model_name)
    model.max_seq_length = min(model.max_seq_length or 512, 512)

    client = chromadb.PersistentClient(path=DB_PATH)
    name = collection_name(chunks_path, model_name)
    try:
        client.delete_collection(name)       # rebuild from scratch each time
    except Exception:
        pass
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})

    for i in tqdm(range(0, len(chunks), BATCH), desc="embedding"):
        batch = chunks[i:i + BATCH]
        emb = model.encode([c["text"] for c in batch], normalize_embeddings=True, show_progress_bar=False)
        col.add(
            ids=[c["chunk_id"] for c in batch],
            embeddings=emb.tolist(),
            documents=[c["text"] for c in batch],
            metadatas=[{
                "doc_id": c["doc_id"], "title": c["title"], "year": c["year"], "topic": c["topic"],
                "page_start": c["page_start"], "page_end": c["page_end"], "ntrs_url": c["ntrs_url"],
            } for c in batch],
        )
    print(f"Done. Collection '{name}' has {col.count()} chunks in ./{DB_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="data/processed/chunks_400.jsonl")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    a = ap.parse_args()
    main(a.chunks, a.model)