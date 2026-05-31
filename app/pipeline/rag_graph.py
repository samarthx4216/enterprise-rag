import uuid
import time
import json
from typing import TypedDict, List, Optional

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from app.pipeline.vectorstore import vector_store
from app.pipeline.reranker import reranker
from app.pipeline.llm import llm_invoke
from app.security.guardrails import spotlight_context
from app.cache.redis_cache import cache_get, cache_set, CacheTier
from app.core.config import settings
import structlog

logger = structlog.get_logger()


# ── State ────────────────────────────────────────────────────
class RAGState(TypedDict):
    query: str
    user_id: str
    query_id: str
    route: Optional[str]
    hyde_answers: List[str]
    retrieved_docs: List[dict]
    reranked_docs: List[dict]
    crag_score: float
    spotlighted_context: str
    answer: str
    self_rag_score: float
    self_rag_retries: int
    sql_query: str
    sql_approved: bool
    sql_results: List[dict]
    pipeline_steps: List[dict]
    error: Optional[str]
    cached: bool
    start_time: float


def add_step(state: RAGState, name: str, status: str, detail: str = "") -> RAGState:
    state["pipeline_steps"].append({
        "name": name,
        "status": status,
        "detail": detail
    })
    return state


# ── Node 1: Intent Router ────────────────────────────────────
async def intent_router(state: RAGState) -> RAGState:
    query = state["query"]

    cached = cache_get(CacheTier.INTENT, query)
    if cached:
        state["route"] = cached
        return add_step(state, "Intent Router", "cached", f"route={cached}")

    prompt_system = """You are a query router. Classify into exactly one:
- rag: knowledge questions, how-to, explanations
- sql: needs database queries (counts, lists, records)
- hybrid: needs both documents AND database

Reply with ONLY one word: rag, sql, or hybrid"""

    route = await llm_invoke(prompt_system, query, temperature=0.0)
    route = route.strip().lower()
    if route not in ("rag", "sql", "hybrid"):
        route = "rag"

    cache_set(CacheTier.INTENT, route, query)
    state["route"] = route
    return add_step(state, "Intent Router", "done", f"route={route}")


# ── Node 2: HyDE ─────────────────────────────────────────────
async def hyde(state: RAGState) -> RAGState:
    query = state["query"]
    prompt = f"""Generate 3 short hypothetical answers for this question.
Separate them with |||

Question: {query}"""

    try:
        resp = await llm_invoke(
            "You are a helpful assistant.",
            prompt,
            temperature=0.7
        )
        answers = [a.strip() for a in resp.split("|||") if a.strip()][:3]
        if not answers:
            answers = [query]
    except Exception:
        answers = [query]

    state["hyde_answers"] = answers
    return add_step(state, "HyDE", "done", f"{len(answers)} hypotheticals")


# ── Node 3: Hybrid Retrieval + RRF ───────────────────────────
async def embed_and_retrieve(state: RAGState) -> RAGState:
    queries = [state["query"]] + state.get("hyde_answers", [])

    all_results = []
    for q in queries:
        results = vector_store.hybrid_search(q, k=settings.top_k_retrieval)
        all_results.extend(results)

    # RRF fusion
    seen_ids = {}
    rrf_k = 60
    for rank, doc in enumerate(all_results):
        doc_id = doc["id"]
        if doc_id not in seen_ids:
            seen_ids[doc_id] = {"doc": doc, "rrf_score": 0}
        seen_ids[doc_id]["rrf_score"] += 1 / (rrf_k + rank + 1)

    fused = sorted(
        seen_ids.values(),
        key=lambda x: x["rrf_score"],
        reverse=True
    )
    docs = [f["doc"] for f in fused[:settings.top_k_retrieval]]
    for f, doc in zip(fused, docs):
        doc["rrf_score"] = f["rrf_score"]

    state["retrieved_docs"] = docs
    return add_step(state, "Hybrid Retrieval + RRF", "done", f"{len(docs)} docs")


# ── Node 4: Cross Encoder Rerank ─────────────────────────────
async def cross_encoder_rerank_node(state: RAGState) -> RAGState:
    docs = state.get("retrieved_docs", [])
    reranked = reranker.rerank(
        state["query"],
        docs,
        top_k=settings.top_k_rerank
    )
    state["reranked_docs"] = reranked
    return add_step(state, "Cross-Encoder Rerank", "done", f"top-{len(reranked)}")


# ── Node 5: CRAG Grader ──────────────────────────────────────
async def crag_grader(state: RAGState) -> RAGState:
    docs = state.get("reranked_docs", [])
    if not docs:
        state["crag_score"] = 0.0
        state["reranked_docs"] = await _tavily_fallback(state["query"])
        return add_step(state, "CRAG Grader", "fallback", "no docs")

    scores = [d.get("rerank_score", d.get("score", 0)) for d in docs]
    avg_score = sum(scores) / len(scores) if scores else 0
    crag_score = min(1.0, max(0.0, (avg_score + 10) / 20))
    state["crag_score"] = crag_score

    if crag_score < settings.crag_relevance_threshold:
        web_docs = await _tavily_fallback(state["query"])
        state["reranked_docs"] = web_docs + docs[:2]
        return add_step(state, "CRAG Grader", "fallback", f"score={crag_score:.2f}")

    return add_step(state, "CRAG Grader", "pass", f"score={crag_score:.2f}")


async def _tavily_fallback(query: str) -> List[dict]:
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=settings.tavily_api_key)
        results = client.search(query, max_results=3)
        return [
            {
                "id": f"web_{i}",
                "content": r.get("content", r.get("snippet", "")),
                "score": r.get("score", 0.5),
                "source": r.get("url", "web"),
                "metadata": {"type": "web"},
            }
            for i, r in enumerate(results.get("results", []))
        ]
    except Exception as e:
        logger.warning("tavily_error", error=str(e))
        return []


# ── Node 6: Spotlighting ─────────────────────────────────────
async def spotlighting_node(state: RAGState) -> RAGState:
    docs = state.get("reranked_docs", [])
    context = spotlight_context(docs)
    state["spotlighted_context"] = context
    return add_step(state, "Spotlighting L8", "done", f"{len(docs)} docs wrapped")


# ── Node 7: LLM Answer ───────────────────────────────────────
async def llm_answer_node(state: RAGState) -> RAGState:
    cached = cache_get(CacheTier.ANSWER, state["query"])
    if cached:
        state["answer"] = cached
        state["cached"] = True
        return add_step(state, "LLM Answer", "cached")

    context = state.get("spotlighted_context", "")
    system = """You are an expert Kubernetes SRE assistant.
Answer using ONLY the provided context documents.
Be precise and actionable. Format code with markdown."""

    user = f"""Context:
{context}

Question: {state['query']}"""

    try:
        answer = await llm_invoke(system, user, temperature=0.1)
        cache_set(CacheTier.ANSWER, answer, state["query"])
        state["answer"] = answer
    except Exception as e:
        state["answer"] = f"Error: {str(e)}"
        state["error"] = str(e)

    return add_step(state, "LLM Answer", "done")


# ── Node 8: Self RAG ─────────────────────────────────────────
async def self_rag_reflect(state: RAGState) -> RAGState:
    answer = state.get("answer", "")
    retries = state.get("self_rag_retries", 0)

    if retries >= settings.self_rag_max_retries:
        return add_step(state, "Self-RAG", "max_retries", f"retries={retries}")

    context = state.get("spotlighted_context", "")[:2000]
    score_prompt = f"""Rate faithfulness 0.0 to 1.0.
1.0 = fully grounded, 0.0 = hallucinated.
Reply with ONLY a number like: 0.85

Context: {context}
Answer: {answer}"""

    try:
        score_str = await llm_invoke(
            "You are a faithfulness evaluator.",
            score_prompt,
            temperature=0.0
        )
        score = float(score_str.strip().split()[0])
        score = max(0.0, min(1.0, score))
    except Exception:
        score = 0.85

    state["self_rag_score"] = score

    if score < settings.self_rag_score_threshold:
        state["self_rag_retries"] = retries + 1
        return add_step(state, "Self-RAG", "regen", f"score={score:.2f}")

    return add_step(state, "Self-RAG", "pass", f"score={score:.2f}")


def should_regen(state: RAGState) -> str:
    score = state.get("self_rag_score", 1.0)
    retries = state.get("self_rag_retries", 0)
    if score < settings.self_rag_score_threshold and retries < settings.self_rag_max_retries:
        return "llm_answer"
    return "finalize"


# ── SQL Nodes ────────────────────────────────────────────────
_pending_sql: dict = {}


async def generate_sql_node(state: RAGState) -> RAGState:
    cached = cache_get(CacheTier.SQL_GEN, state["query"])
    if cached:
        state["sql_query"] = cached
        return add_step(state, "Generate SQL", "cached")

    schema = """Tables:
- pods(id, name, namespace, status, cpu_usage, memory_usage, node_name, created_at)
- nodes(id, name, status, cpu_capacity, memory_capacity, region)
- incidents(id, pod_id, type, severity, message, resolved, created_at)
- deployments(id, name, namespace, replicas, ready_replicas, image, created_at)
- services(id, name, namespace, type, cluster_ip, external_ip)"""

    prompt = f"""{schema}

Generate a SELECT SQL query for: {state['query']}
Rules:
- Only SELECT
- Add LIMIT 100
- Return ONLY the SQL, no explanation"""

    sql = await llm_invoke(
        "You are a PostgreSQL expert. Generate safe SELECT queries only.",
        prompt,
        temperature=0.0
    )
    sql = sql.strip().strip("```sql").strip("```").strip()
    cache_set(CacheTier.SQL_GEN, sql, state["query"])
    state["sql_query"] = sql
    return add_step(state, "Generate SQL", "done", sql[:60] + "...")


async def validate_sql_node(state: RAGState) -> RAGState:
    sql = state.get("sql_query", "")
    sql_lower = sql.lower()

    blocked = ["drop", "delete", "update", "insert", "alter", "truncate"]
    for word in blocked:
        if f" {word} " in f" {sql_lower} ":
            state["error"] = f"Blocked keyword: {word}"
            state["sql_query"] = ""
            return add_step(state, "Validate SQL", "blocked", word)

    if "select" not in sql_lower:
        state["error"] = "Only SELECT allowed"
        state["sql_query"] = ""
        return add_step(state, "Validate SQL", "blocked", "not SELECT")

    return add_step(state, "Validate SQL", "pass")


async def hitl_interrupt_node(state: RAGState) -> RAGState:
    qid = state["query_id"]
    _pending_sql[qid] = {
        "sql": state["sql_query"],
        "query": state["query"],
        "approved": None,
    }
    state["sql_approved"] = False
    return add_step(state, "HITL Interrupt", "pending", "awaiting approval")


async def execute_sql_node(state: RAGState) -> RAGState:
    if not state.get("sql_approved", False):
        state["sql_results"] = []
        return add_step(state, "Execute SQL", "skipped", "not approved")

    sql = state.get("sql_query", "")
    cached = cache_get(CacheTier.SQL_RESULT, sql)
    if cached:
        state["sql_results"] = cached
        return add_step(state, "Execute SQL", "cached")

    try:
        import asyncpg
        conn = await asyncpg.connect(settings.postgres_url)
        rows = await conn.fetch(sql)
        await conn.close()
        results = [dict(row) for row in rows]
        cache_set(CacheTier.SQL_RESULT, results, sql)
        state["sql_results"] = results
        return add_step(state, "Execute SQL", "done", f"{len(results)} rows")
    except Exception as e:
        state["error"] = str(e)
        state["sql_results"] = []
        return add_step(state, "Execute SQL", "error", str(e)[:60])


async def format_sql_results_node(state: RAGState) -> RAGState:
    results = state.get("sql_results", [])
    if not results:
        state["answer"] = state.get("error", "No results or not approved.")
        return add_step(state, "Format SQL", "empty")

    rows_text = json.dumps(results[:20], default=str, indent=2)
    answer = await llm_invoke(
        "You are a data analyst. Summarize results clearly.",
        f"Query: {state['query']}\n\nResults:\n{rows_text}",
        temperature=0.1
    )
    state["answer"] = answer
    return add_step(state, "Format SQL", "done", f"{len(results)} rows")


async def finalize_node(state: RAGState) -> RAGState:
    elapsed = (time.time() - state["start_time"]) * 1000
    return add_step(state, "Finalize", "done", f"{elapsed:.0f}ms")


# ── Route Conditions ─────────────────────────────────────────
def route_after_intent(state: RAGState) -> str:
    return state.get("route", "rag")


def sql_valid(state: RAGState) -> str:
    if state.get("error") or not state.get("sql_query"):
        return "finalize"
    return "hitl"


# ── Build Graph ──────────────────────────────────────────────
def build_rag_graph():
    g = StateGraph(RAGState)

    g.add_node("intent_router", intent_router)
    g.add_node("hyde", hyde)
    g.add_node("hybrid_retrieval", embed_and_retrieve)
    g.add_node("rerank", cross_encoder_rerank_node)
    g.add_node("crag", crag_grader)
    g.add_node("spotlight", spotlighting_node)
    g.add_node("llm_answer", llm_answer_node)
    g.add_node("self_rag", self_rag_reflect)
    g.add_node("finalize", finalize_node)
    g.add_node("generate_sql", generate_sql_node)
    g.add_node("validate_sql", validate_sql_node)
    g.add_node("hitl", hitl_interrupt_node)
    g.add_node("execute_sql", execute_sql_node)
    g.add_node("format_sql", format_sql_results_node)

    g.set_entry_point("intent_router")

    g.add_conditional_edges("intent_router", route_after_intent, {
        "rag": "hyde",
        "hybrid": "hyde",
        "sql": "generate_sql",
    })

    # RAG path
    g.add_edge("hyde", "hybrid_retrieval")
    g.add_edge("hybrid_retrieval", "rerank")
    g.add_edge("rerank", "crag")
    g.add_edge("crag", "spotlight")
    g.add_edge("spotlight", "llm_answer")
    g.add_edge("llm_answer", "self_rag")
    g.add_conditional_edges("self_rag", should_regen, {
        "llm_answer": "llm_answer",
        "finalize": "finalize",
    })

    # SQL path
    g.add_edge("generate_sql", "validate_sql")
    g.add_conditional_edges("validate_sql", sql_valid, {
        "hitl": "hitl",
        "finalize": "finalize",
    })
    g.add_edge("hitl", "execute_sql")
    g.add_edge("execute_sql", "format_sql")
    g.add_edge("format_sql", "finalize")
    g.add_edge("finalize", END)

    memory = MemorySaver()
    return g.compile(checkpointer=memory)


rag_graph = build_rag_graph()


# ── Public API ───────────────────────────────────────────────
async def run_rag_pipeline(query: str, user_id: str = "anon") -> dict:
    query_id = str(uuid.uuid4())
    initial_state: RAGState = {
        "query": query,
        "user_id": user_id,
        "query_id": query_id,
        "route": None,
        "hyde_answers": [],
        "retrieved_docs": [],
        "reranked_docs": [],
        "crag_score": 0.0,
        "spotlighted_context": "",
        "answer": "",
        "self_rag_score": 0.0,
        "self_rag_retries": 0,
        "sql_query": "",
        "sql_approved": False,
        "sql_results": [],
        "pipeline_steps": [],
        "error": None,
        "cached": False,
        "start_time": time.time(),
    }

    config = {"configurable": {"thread_id": query_id}}
    final_state = await rag_graph.ainvoke(initial_state, config=config)
    latency_ms = (time.time() - final_state["start_time"]) * 1000

    return {
        "query_id": query_id,
        "answer": final_state["answer"],
        "route": final_state["route"],
        "sources": final_state.get("reranked_docs", [])[:5],
        "pipeline_steps": final_state["pipeline_steps"],
        "self_rag_score": final_state.get("self_rag_score"),
        "crag_score": final_state.get("crag_score"),
        "cached": final_state.get("cached", False),
        "latency_ms": latency_ms,
        "sql_pending": final_state.get("sql_query") and not final_state.get("sql_approved"),
    }


def approve_sql(query_id: str, approved: bool) -> bool:
    if query_id in _pending_sql:
        _pending_sql[query_id]["approved"] = approved
        return True
    return False


def get_pending_sql(query_id: str) -> Optional[dict]:
    return _pending_sql.get(query_id)