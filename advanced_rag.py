"""Local dense retrieval and reciprocal-rank fusion over public documents."""
import os
from functools import lru_cache
from threading import RLock

from inspection_agent import ROOT, retrieve, InspectionTools, document_chunks


class HybridIndex:
    def __init__(self, encode, root=ROOT):
        from qdrant_client import QdrantClient, models
        from langchain_core.documents import Document

        self.encode = encode
        self.root = root
        self.lock = RLock()
        docs = [Document(page_content=record["text"],
                         metadata={"source": record["source"]})
                for record in document_chunks(root)]
        vectors = encode([d.page_content for d in docs])
        if not docs or len(vectors) != len(docs) or not len(vectors[0]):
            raise ValueError("invalid document embeddings")
        self.db = QdrantClient(":memory:")
        self.db.create_collection("experiments", vectors_config=models.VectorParams(
            size=len(vectors[0]), distance=models.Distance.COSINE))
        self.db.upsert("experiments", points=[
            models.PointStruct(id=i, vector=list(v), payload={
                "source": d.metadata["source"], "text": d.page_content})
            for i, (d, v) in enumerate(zip(docs, vectors))])

    def dense_search(self, query, limit=4):
        """Pure cosine retrieval, sharing the same corpus and embedding as hybrid."""
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            raise ValueError("query must contain 1–500 characters")
        if not 1 <= limit <= 60:
            raise ValueError("invalid dense limit")
        with self.lock:
            points = self.db.query_points("experiments", query=list(self.encode([query])[0]),
                                          limit=limit).points
        return [{**p.payload, "cosine_score": p.score} for p in points]

    def search(self, query, limit=4):
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            raise ValueError("query must contain 1–500 characters")
        if not 1 <= limit <= 20:
            raise ValueError("limit must be 1–20")
        dense = self.dense_search(query, limit * 3)
        lexical = retrieve(query, self.root, limit * 3)
        scores, records = {}, {}
        for ranking in (lexical, [{k: v for k, v in p.items() if k != "cosine_score"} for p in dense]):
            for rank, record in enumerate(ranking, 1):
                key = record["source"]
                records[key] = dict(record)
                scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
        keys = sorted(scores, key=lambda k: (-scores[k], k))[:limit]
        return [{**records[k], "rrf_score": scores[k]} for k in keys]


_index_lock = RLock()


@lru_cache(maxsize=1)
def _load_index():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(os.getenv("EGOHAND_EMBEDDING_MODEL", "BAAI/bge-m3"),
                                device=os.getenv("EGOHAND_EMBEDDING_DEVICE", "cpu"))
    def encode(texts):
        return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).tolist()
    return HybridIndex(encode)


def get_index():
    with _index_lock:
        return _load_index()


def hybrid_retrieve(query, limit=4):
    return get_index().search(query, limit)


class HybridTools(InspectionTools):
    def execute(self, name, args):
        if name == "search_experiment_docs":
            if not isinstance(args, dict) or set(args) != {"query"}:
                raise ValueError("expected query only")
            return {"hits": hybrid_retrieve(args["query"])}
        return super().execute(name, args)
