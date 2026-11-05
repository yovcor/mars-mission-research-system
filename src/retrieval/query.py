"""
Phase 4: try retrieval by hand (no LLM yet).

Usage:
    python src/retrieval/query.py "Why is sending humans to Mars so difficult?"
    python src/retrieval/query.py "How much radiation do astronauts get on a Mars trip?" --k 8 --topic radiation
"""
import argparse

import chromadb
from sentence_transformers import SentenceTransformer

from build_index import DB_PATH, collection_name

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

ap = argparse.ArgumentParser()
ap.add_argument("question")
ap.add_argument("--chunks", default="data/processed/chunks_400.jsonl")
ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--topic", default=None)
a = ap.parse_args()

model = SentenceTransformer(a.model)
col = chromadb.PersistentClient(path=DB_PATH).get_collection(collection_name(a.chunks, a.model))
prefix = BGE_QUERY_PREFIX if "bge" in a.model.lower() else ""
q = model.encode([prefix + a.question], normalize_embeddings=True).tolist()
res = col.query(query_embeddings=q, n_results=a.k, where={"topic": a.topic} if a.topic else None)

print(f"\nQ: {a.question}\n")
for rank, (doc, meta, dist) in enumerate(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]), 1):
    print(f"[{rank}] similarity {1 - dist:.3f} | {meta['title'][:80]} ({meta['year']}) | {meta['doc_id']} pp. {meta['page_start']}-{meta['page_end']}")
    print("    " + doc[:350].replace("\n", " ") + " ...\n")