from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Groq (free LLM)
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    # Tavily (free web search)
    tavily_api_key: str = ""

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "enterprise_rag"

    # PostgreSQL
    postgres_url: str = "postgresql://raguser:ragpass@localhost/ragdb"

    # Redis
    redis_url: str = "redis://localhost:6379"

    # Security
    jwt_secret: str = "supersecret123"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    # Embeddings (local, free)
    embed_model: str = "all-MiniLM-L6-v2"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Pipeline
    crag_relevance_threshold: float = 0.7
    self_rag_score_threshold: float = 0.8
    self_rag_max_retries: int = 2
    rate_limit_per_minute: int = 20
    token_budget_per_day: int = 100000
    top_k_retrieval: int = 10
    top_k_rerank: int = 5

    class Config:
        env_file = ".env"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()