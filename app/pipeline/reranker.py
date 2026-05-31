from typing import List, Optional
from sentence_transformers import CrossEncoder
from app.core.config import settings
import structlog

logger = structlog.get_logger()


class Reranker:
    def __init__(self):
        self._model: Optional[CrossEncoder] = None

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            logger.info("loading_reranker", model=settings.rerank_model)
            self._model = CrossEncoder(settings.rerank_model)
        return self._model

    def rerank(self, query: str, docs: List[dict], top_k: int = None) -> List[dict]:
        top_k = top_k or settings.top_k_rerank
        if not docs:
            return []

        pairs = [(query, doc["content"]) for doc in docs]
        try:
            scores = self.model.predict(pairs)
        except Exception as e:
            logger.warning("reranker_error", error=str(e))
            return docs[:top_k]

        for doc, score in zip(docs, scores):
            doc["rerank_score"] = float(score)

        reranked = sorted(
            docs,
            key=lambda x: x.get("rerank_score", 0),
            reverse=True
        )
        return reranked[:top_k]


reranker = Reranker()