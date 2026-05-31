import time
import uuid
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

import structlog

from app.core.config import settings
from app.models.schemas import (
    QueryRequest, QueryResponse, SourceDoc, PipelineStep,
    SQLApprovalRequest, IngestRequest, LoginRequest, TokenResponse,
    MetricsResponse, HealthResponse, RouteType,
)
from app.security.guardrails import security_pipeline, create_token, verify_token
from app.cache.redis_cache import cache_stats, get_redis
from app.pipeline.rag_graph import run_rag_pipeline, approve_sql, get_pending_sql
from app.pipeline.vectorstore import vector_store
from app.pipeline.llm import llm_health

logger = structlog.get_logger()

# ── Metrics ──────────────────────────────────────────────────
_metrics = {
    "queries": [],
    "route_counts": {"rag": 0, "sql": 0, "hybrid": 0},
    "guardrail_blocks": 0,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("startup", model=settings.groq_model)
    yield
    logger.info("shutdown")


app = FastAPI(
    title="Enterprise RAG API",
    description="Advanced RAG — Groq + LangGraph + Qdrant",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Auth ─────────────────────────────────────────────────────
@app.post("/auth/login", response_model=TokenResponse, tags=["Auth"])
async def login(req: LoginRequest):
    if len(req.username) < 2:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_token(req.username)
    return TokenResponse(access_token=token)


# ── Query ────────────────────────────────────────────────────
@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query(req: QueryRequest):
    user_id = req.user_id
    start = time.time()

    # Input security
    try:
        sanitized_query, sec_steps = security_pipeline.run_input(req.query, user_id)
    except HTTPException as e:
        _metrics["guardrail_blocks"] += 1
        raise

    # Run pipeline
    try:
        result = await run_rag_pipeline(sanitized_query, user_id)
    except Exception as e:
        logger.error("pipeline_error", error=str(e))
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")

    # Output security
    answer, out_steps = security_pipeline.run_output(result["answer"])

    # Metrics
    latency = (time.time() - start) * 1000
    route = result.get("route", "rag")
    _metrics["route_counts"][route] = _metrics["route_counts"].get(route, 0) + 1
    _metrics["queries"].append({
        "query": req.query[:100],
        "route": route,
        "latency_ms": latency,
        "cached": result.get("cached", False),
        "timestamp": datetime.utcnow().isoformat(),
    })
    if len(_metrics["queries"]) > 500:
        _metrics["queries"] = _metrics["queries"][-500:]

    # Build steps
    all_steps = []
    for s in sec_steps:
        all_steps.append(PipelineStep(
            name=s["name"],
            status=s["status"],
            detail=s.get("detail")
        ))
    for s in result.get("pipeline_steps", []):
        all_steps.append(PipelineStep(
            name=s["name"],
            status=s["status"],
            detail=s.get("detail")
        ))
    for s in out_steps:
        all_steps.append(PipelineStep(
            name=s["name"],
            status=s["status"],
            detail=s.get("detail")
        ))

    # Build sources
    sources = [
        SourceDoc(
            id=str(d.get("id", i)),
            content=d.get("content", "")[:300],
            score=d.get("rerank_score", d.get("score", 0)),
            source=d.get("source", "unknown"),
            metadata=d.get("metadata", {}),
        )
        for i, d in enumerate(result.get("sources", []))
    ]

    return QueryResponse(
        answer=answer,
        route=RouteType(route),
        sources=sources,
        pipeline_steps=all_steps,
        self_rag_score=result.get("self_rag_score"),
        crag_score=result.get("crag_score"),
        cached=result.get("cached", False),
        latency_ms=latency,
        query_id=result["query_id"],
    )


# ── SQL Approval ─────────────────────────────────────────────
@app.get("/sql/pending/{query_id}", tags=["SQL"])
async def get_pending(query_id: str):
    pending = get_pending_sql(query_id)
    if not pending:
        raise HTTPException(status_code=404, detail="No pending SQL")
    return pending


@app.post("/sql/approve", tags=["SQL"])
async def approve(req: SQLApprovalRequest):
    ok = approve_sql(req.query_id, req.approved)
    if not ok:
        raise HTTPException(status_code=404, detail="Query not found")
    return {
        "status": "approved" if req.approved else "rejected",
        "query_id": req.query_id
    }


# ── Ingest ───────────────────────────────────────────────────
@app.post("/ingest", tags=["Data"])
async def ingest(req: IngestRequest):
    try:
        metas = req.metadatas or [{"source": req.source} for _ in req.texts]
        count = vector_store.upsert(req.texts, metas)
        return {"ingested": count, "collection": settings.qdrant_collection}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Metrics ──────────────────────────────────────────────────
@app.get("/metrics", response_model=MetricsResponse, tags=["Monitoring"])
async def get_metrics():
    queries = _metrics["queries"]
    total = len(queries)
    cache_data = cache_stats()
    avg_latency = sum(q["latency_ms"] for q in queries) / total if total else 0

    top = {}
    for q in queries:
        text = q["query"]
        top[text] = top.get(text, 0) + 1
    top_queries = sorted(top.items(), key=lambda x: x[1], reverse=True)[:5]

    return MetricsResponse(
        total_queries=total,
        cache_hits=cache_data["hits"],
        cache_hit_rate=cache_data["hit_rate"],
        avg_latency_ms=round(avg_latency, 1),
        route_distribution=_metrics["route_counts"],
        guardrail_blocks=_metrics["guardrail_blocks"],
        top_queries=[{"query": q, "count": c} for q, c in top_queries],
    )


@app.get("/cache/stats", tags=["Monitoring"])
async def cache_statistics():
    return cache_stats()


# ── Health ───────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
async def health():
    try:
        vector_store.qdrant.get_collections()
        qdrant_ok = True
    except Exception:
        qdrant_ok = False

    try:
        r = get_redis()
        redis_ok = r is not None and r.ping()
    except Exception:
        redis_ok = False

    try:
        import asyncpg
        conn = await asyncpg.connect(settings.postgres_url)
        await conn.execute("SELECT 1")
        await conn.close()
        pg_ok = True
    except Exception:
        pg_ok = False

    groq_ok = await llm_health()

    return HealthResponse(
        status="healthy" if all([qdrant_ok, redis_ok, pg_ok, groq_ok]) else "degraded",
        qdrant=qdrant_ok,
        postgres=pg_ok,
        redis=redis_ok,
        groq=groq_ok,
        timestamp=datetime.utcnow(),
    )


@app.get("/collection/info", tags=["Data"])
async def collection_info():
    return vector_store.collection_info()