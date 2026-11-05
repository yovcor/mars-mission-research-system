"""Reusable retriever: loads the embedding model and Chroma collection once, then answers search() calls."""
import chromadb
from sentence_transformers import SentenceTransformer

DB_PATH = "chroma_db"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def collection_name(chunks_path, model):
    from pathlib import Path
    short = model.split("/")[-1].replace(".", "-")
    return f"mars_{Path(chunks_path).stem}_{short}"[:63]


class Retriever:
    def __init__(self, chunks="data/processed/chunks_400.jsonl", model="BAAI/bge-small-en-v1.5"):
        self.model = SentenceTransformer(model)
        self.prefix = BGE_QUERY_PREFIX if "bge" in model.lower() else ""
        self.col = chromadb.PersistentClient(path=DB_PATH).get_collection(collection_name(chunks, model))

    def search(self, question, k=5, topic=None):
        q = self.model.encode([self.prefix + question], normalize_embeddings=True).tolist()
        res = self.col.query(query_embeddings=q, n_results=k, where={"topic": topic} if topic else None)
        out = []
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            out.append({
                "chunk_id": cid, "doc_id": meta["doc_id"], "title": meta["title"], "year": meta["year"],
                "page_start": meta["page_start"], "page_end": meta["page_end"], "ntrs_url": meta["ntrs_url"],
                "text": doc, "similarity": 1 - dist,
            })
        top = out[0]["similarity"] if out else 0.0
        for h in out:
            h["gate_sim"] = top          # dense top-1 similarity of the query: the signal used for refusal gating
        return out