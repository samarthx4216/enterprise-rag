from typing import List, Optional
import numpy as np

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    SparseIndexParams, SparseVectorParams,
    NamedVector, NamedSparseVector, SparseVector,
)
from sentence_transformers import SentenceTransformer

from app.core.config import settings
from app.cache.redis_cache import cache_get, cache_set, CacheTier
import structlog

logger = structlog.get_logger()

DENSE_DIM = 384
COLLECTION = settings.qdrant_collection


class VectorStore:
    def __init__(self):
        self._embed_model: Optional[SentenceTransformer] = None
        self._qdrant: Optional[QdrantClient] = None

    @property
    def embed_model(self) -> SentenceTransformer:
        if self._embed_model is None:
            logger.info("loading_embed_model", model=settings.embed_model)
            self._embed_model = SentenceTransformer(settings.embed_model)
        return self._embed_model

    @property
    def qdrant(self) -> QdrantClient:
        if self._qdrant is None:
            self._qdrant = QdrantClient(url=settings.qdrant_url)
            self._ensure_collection()
        return self._qdrant

    def _ensure_collection(self):
        existing = [c.name for c in self._qdrant.get_collections().collections]
        if COLLECTION not in existing:
            self._qdrant.create_collection(
                collection_name=COLLECTION,
                vectors_config={
                    "dense": VectorParams(
                        size=DENSE_DIM,
                        distance=Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    "sparse": SparseVectorParams(
                        index=SparseIndexParams()
                    )
                },
            )
            logger.info("collection_created", name=COLLECTION)

    def embed(self, texts: List[str]) -> np.ndarray:
        results = []
        to_embed = []
        to_embed_idx = []

        for i, text in enumerate(texts):
            try:
                cached = cache_get(CacheTier.EMBEDDING, text[:200])
            except Exception:
                cached = None
            if cached:
                results.append((i, cached))
            else:
                to_embed.append(text)
                to_embed_idx.append(i)

        if to_embed:
            vecs = self.embed_model.encode(
                to_embed,
                normalize_embeddings=True
            ).tolist()
            for idx, vec in zip(to_embed_idx, vecs):
                try:
                    cache_set(CacheTier.EMBEDDING, vec, texts[idx][:200])
                except Exception:
                    pass
                results.append((idx, vec))

        results.sort(key=lambda x: x[0])
        return np.array([r[1] for r in results])

    def _bm25_sparse(self, text: str) -> SparseVector:
        import re
        from collections import Counter
        tokens = re.findall(r"\w+", text.lower())
        tf = Counter(tokens)
        total = sum(tf.values())
        indices, values = [], []
        for token, count in tf.items():
            h = hash(token) % 30000
            indices.append(abs(h))
            values.append(count / total)
        return SparseVector(indices=indices, values=values)

    def upsert(self, texts: List[str], metadatas: Optional[List[dict]] = None) -> int:
        if metadatas is None:
            metadatas = [{} for _ in texts]
        dense_vecs = self.embed(texts)
        points = []
        for i, (text, meta, dvec) in enumerate(zip(texts, metadatas, dense_vecs)):
            sparse = self._bm25_sparse(text)
            points.append(
                PointStruct(
                    id=abs(hash(text + str(i))) % (2**31),
                    vector={
                        "dense": dvec.tolist(),
                        "sparse": sparse
                    },
                    payload={"content": text, **meta},
                )
            )
        self.qdrant.upsert(collection_name=COLLECTION, points=points)
        return len(points)

    def hybrid_search(self, query: str, k: int = None) -> List[dict]:
        k = k or settings.top_k_retrieval
        dense_vec = self.embed([query])[0].tolist()
        sparse_vec = self._bm25_sparse(query)

        dense_results = self.qdrant.search(
            collection_name=COLLECTION,
            query_vector=NamedVector(name="dense", vector=dense_vec),
            limit=k,
            with_payload=True,
            score_threshold=0.0,
        )

        try:
            sparse_results = self.qdrant.search(
                collection_name=COLLECTION,
                query_vector=NamedSparseVector(
                    name="sparse",
                    vector=sparse_vec
                ),
                limit=k,
                with_payload=True,
            )
        except Exception:
            sparse_results = []

        rrf_k = 60
        scores = {}
        payloads = {}

        for rank, hit in enumerate(dense_results):
            pid = hit.id
            scores[pid] = scores.get(pid, 0) + 1 / (rrf_k + rank + 1)
            payloads[pid] = hit.payload
            payloads[pid]["_dense_score"] = hit.score

        for rank, hit in enumerate(sparse_results):
            pid = hit.id
            scores[pid] = scores.get(pid, 0) + 1 / (rrf_k + rank + 1)
            if pid not in payloads:
                payloads[pid] = hit.payload

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
        return [
            {
                "id": str(pid),
                "content": payloads[pid].get("content", ""),
                "score": score,
                "source": payloads[pid].get("source", "unknown"),
                "metadata": {
                    kk: v for kk, v in payloads[pid].items()
                    if not kk.startswith("_")
                },
            }
            for pid, score in ranked
        ]

    def collection_info(self) -> dict:
        try:
            info = self.qdrant.get_collection(COLLECTION)
            return {
                "count": info.points_count,
                "status": info.status
            }
        except Exception:
            return {"count": 0, "status": "error"}


vector_store = VectorStore()