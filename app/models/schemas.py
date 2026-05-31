from pydantic import BaseModel, Field
from typing import Optional, List
from enum import Enum
from datetime import datetime


class RouteType(str, Enum):
    RAG = "rag"
    SQL = "sql"
    HYBRID = "hybrid"


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    route_hint: Optional[RouteType] = None
    user_id: str = "anonymous"


class SourceDoc(BaseModel):
    id: str
    content: str
    score: float
    source: str
    metadata: dict = {}


class PipelineStep(BaseModel):
    name: str
    status: str
    duration_ms: Optional[float] = None
    detail: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    route: RouteType
    sources: List[SourceDoc] = []
    pipeline_steps: List[PipelineStep] = []
    self_rag_score: Optional[float] = None
    crag_score: Optional[float] = None
    cached: bool = False
    latency_ms: float = 0
    query_id: str


class SQLApprovalRequest(BaseModel):
    query_id: str
    approved: bool
    reviewer: str = "human"


class IngestRequest(BaseModel):
    texts: List[str]
    metadatas: Optional[List[dict]] = None
    source: str = "manual"


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class MetricsResponse(BaseModel):
    total_queries: int
    cache_hits: int
    cache_hit_rate: float
    avg_latency_ms: float
    route_distribution: dict
    guardrail_blocks: int
    top_queries: List[dict]


class HealthResponse(BaseModel):
    status: str
    qdrant: bool
    postgres: bool
    redis: bool
    groq: bool
    timestamp: datetime