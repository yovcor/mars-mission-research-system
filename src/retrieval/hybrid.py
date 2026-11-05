"""
Phase 7: hybrid retrieval (dense + BM25, fused with Reciprocal Rank Fusion) and optional cross-encoder re-ranking.

Use through build():
    from retrieval.hybrid import build
    retriever = build("dense" | "hybrid" | "hybrid_rerank")
    hits = retriever.search("Why is Mars hard?", k=5)

Every hit has the same fields as the dense Retriever, plus dense_similarity (None if the chunk was not in the dense
top list) and, for hybrid_rerank, `similarity` = re-ranker relevance score squashed into 0-1. `gate_sim` = dense top-1 similarity of the query (the refusal-gate
signal: the re-ranker's own scores are NOT a reliable out-of-scope signal).
"""
import json
import math
import re

import numpy as np
from rank_bm25 import BM25Okapi

STOPWORDS = set("a an and are as at be by for from has have in is it its of on or that the this to was were will with which "
                "what why how do does can could would should than then these those their there into about over under between".split())


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def squash(x):
    x = float(x)
    return x if 0.0 <= x <= 1.0 else 1.0 / (1.0 + math.exp(-x))


class HybridRetriever:
    def __init__(self, dense, chunks_path, reranker=None, dense_k=50, bm25_k=50, rrf_k=60, rerank_top=30):
        self.dense, self.reranker = dense, reranker
        self.dense_k, self.bm25_k, self.rrf_k, self.rerank_top = dense_k, bm25_k, rrf_k, rerank_top
        self.chunks = [json.loads(line) for line in open(chunks_path, encoding="utf-8")]
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    def _hit(self, c, **extra):
        h = {"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "title": c["title"], "year": c["year"],
             "page_start": c["page_start"], "page_end": c["page_end"], "ntrs_url": c["ntrs_url"], "text": c["text"],
             "topic": c["topic"], "similarity": 0.0, "dense_similarity": None}
        h.update(extra)
        return h

    def search(self, question, k=5, topic=None):
        dense_hits = self.dense.search(question, k=self.dense_k, topic=topic)
        dense_sim = {h["chunk_id"]: h["similarity"] for h in dense_hits}
        gate = dense_hits[0]["similarity"] if dense_hits else 0.0
        scores = self.bm25.get_scores(tokenize(question))
        order = np.argsort(-scores)
        bm25_ids = []
        for i in order:
            if scores[i] <= 0 or len(bm25_ids) >= self.bm25_k:
                break
            c = self.chunks[i]
            if topic and c["topic"] != topic:
                continue
            bm25_ids.append(c["chunk_id"])

        fused = {}
        for lst in ([h["chunk_id"] for h in dense_hits], bm25_ids):
            for rank, cid in enumerate(lst, 1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
        ranked = sorted(fused, key=lambda cid: -fused[cid])
        if topic:
            ranked = [cid for cid in ranked if self.by_id[cid]["topic"] == topic]

        if self.reranker is None:
            return [self._hit(self.by_id[cid], similarity=dense_sim.get(cid, 0.0), dense_similarity=dense_sim.get(cid),
                              rrf=fused[cid], gate_sim=gate) for cid in ranked[:k]]

        cands = ranked[:max(self.rerank_top, k)]
        pairs = [(question, self.by_id[cid]["text"]) for cid in cands]
        raw = self.reranker.predict(pairs)
        order2 = sorted(range(len(cands)), key=lambda i: -float(raw[i]))
        return [self._hit(self.by_id[cands[i]], similarity=squash(raw[i]), dense_similarity=dense_sim.get(cands[i]),
                          rrf=fused[cands[i]], gate_sim=gate) for i in order2[:k]]


def build(kind="dense", chunks="data/processed/chunks_400.jsonl", model="BAAI/bge-small-en-v1.5",
          reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2", rerank_top=20):
    from retrieval.retriever import Retriever
    dense = Retriever(chunks=chunks, model=model)
    if kind == "dense":
        return dense
    reranker = None
    if kind == "hybrid_rerank":
        from sentence_transformers import CrossEncoder
        reranker = CrossEncoder(reranker_model, max_length=512)
    elif kind != "hybrid":
        raise ValueError(f"unknown retriever kind {kind}")
    return HybridRetriever(dense, chunks, reranker=reranker, rerank_top=rerank_top)