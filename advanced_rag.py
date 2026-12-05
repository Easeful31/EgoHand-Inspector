"""Local dense retrieval and reciprocal-rank fusion over public documents."""
import os
from functools import lru_cache
from threading import RLock

from inspection_agent import DOCS, ROOT, retrieve, InspectionTools


class HybridIndex:
    def __init__(self, encode, root=ROOT):
        from qdrant_client import QdrantClient, models
        from langchain_core.documents import Document

        self.encode = encode
        self.root = root
        self.lock = RLock()
        docs = []
        for name in DOCS:
            lines = (root / name).read_text(encoding="utf-8").splitlines()
            for start in range(0, len(lines), 6):
                end = min(start + 8, len(lines))
                text = "\n".join(lines[start:end])
                if text.strip():
                    docs.append(Document(page_content=text,
                                         metadata={"source": f"{name}:L{start+1}-L{end}"}))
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

    def search(self, query, limit=4):
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            raise ValueError("query must contain 1–500 characters")
        if not 1 <= limit <= 20:
            raise ValueError("limit must be 1–20")
        with self.lock:
            dense = self.db.query_points("experiments", query=list(self.encode([query])[0]),
                                         limit=limit * 3).points
        lexical = retrieve(query, self.root, limit * 3)
        scores, records = {}, {}
        for ranking in (lexical, [p.payload for p in dense]):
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


def hybrid_retrieve(query, limit=4):
    with _index_lock:
        index = _load_index()
    return index.search(query, limit)


class HybridTools(InspectionTools):
    def execute(self, name, args):
        if name == "search_experiment_docs":
            if not isinstance(args, dict) or set(args) != {"query"}:
                raise ValueError("expected query only")
            return {"hits": hybrid_retrieve(args["query"])}
        return super().execute(name, args)
