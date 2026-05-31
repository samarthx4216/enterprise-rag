# Enterprise Advanced RAG System
### LangGraph + Groq (FREE) + Qdrant + PostgreSQL + Redis

> Complete implementation of Enterprise RAG with Hybrid Search, ReRanking, HyDE, CRAG, Self-RAG, Text2SQL, Caching & 9-Layer Guardrails — **100% Free APIs**

---

## 🏗️ Architecture

```
SRE/User
   │
   ▼
FastAPI (JWT Auth)
   │
   ▼
Input Security Pipeline (9 Layers)
L1  Pydantic + Regex (injection detection)
L4a JWT Auth
L4b Rate Limit (20 req/min)
L6  Token Budget (100k/day)
L5  Input Restructure (512 token truncate)
L7a PII Redaction (email, phone, SSN, IP)
   │
   ▼
LangGraph State Machine
├── Intent Router → rag | sql | hybrid
│
├── RAG/Hybrid Path:
│   HyDE (3 hypotheticals)
│   → Embed (all-MiniLM-L6-v2, local FREE)
│   → Hybrid Search (Dense + BM25 sparse, Qdrant)
│   → RRF Fusion (k=60)
│   → Cross-Encoder Rerank (ms-marco, local FREE)
│   → CRAG Grader (score<0.7 → Tavily web fallback)
│   → Spotlighting L8 (XML-delimited context)
│   → LLM Answer (Groq llama-3.3-70b FREE)
│   → Self-RAG Reflect (score<0.8 → regen, max 2)
│
└── SQL Path:
    Generate SQL (Groq, schema-aware)
    → Validate (SELECT-only, blocklist)
    → HITL interrupt() (human approval)
    → Execute (PostgreSQL)
    → Format Results (Groq summarize)
   │
   ▼
Output Security Pipeline
L7b Output Moderation + PII Redaction
L9  Pydantic Schema Validation
   │
   ▼
5-Tier Redis Cache
Embedding TTL:7d | Intent TTL:24h | SQL TTL:15m | Answer TTL:1h
```

---

## 🆓 Free Stack (All Paid Services Replaced)

| Original (Paid) | Free Replacement | Limit |
|---|---|---|
| GPT-4o | **Groq llama-3.3-70b-versatile** | 6,000 req/day |
| text-embedding-3-small | **all-MiniLM-L6-v2** (local) | Unlimited |
| Voyage AI Reranker | **cross-encoder/ms-marco** (local) | Unlimited |
| Upstash Redis (paid) | **Upstash Redis free tier** | 10k cmd/day |
| Tavily (paid) | **Tavily free tier** | 1,000/month |
| Qdrant Cloud (paid) | **Qdrant Docker** (local) | Unlimited |

---

## 🚀 Quick Start

### 1. Get Free API Keys

```bash
# Groq (LLM) - FREE 6000 req/day
# Sign up at: https://console.groq.com
GROQ_API_KEY=gsk_...

# Tavily (web search fallback) - FREE 1000/month
# Sign up at: https://tavily.com
TAVILY_API_KEY=tvly_...
```

### 2. Setup Environment

```bash
git clone <repo>
cd enterprise-rag

# Copy and fill env
cp .env.example .env
# Edit .env with your GROQ_API_KEY and TAVILY_API_KEY
```

### 3. Start Infrastructure

```bash
# Starts: Qdrant + PostgreSQL + Redis
docker compose up -d qdrant postgres redis

# Verify
docker compose ps
```

### 4. Install Backend Dependencies

```bash
cd backend

# Option A: Using pip
pip install -r requirements.txt

# Option B: Using uv (faster)
pip install uv
uv pip install -r requirements.txt

# Download local embedding + reranker models (~200MB one-time)
python -c "
from sentence_transformers import SentenceTransformer, CrossEncoder
SentenceTransformer('all-MiniLM-L6-v2')
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
print('Models downloaded!')
"
```

### 5. Seed Knowledge Base

```bash
# From backend/ directory
python scripts/seed_docs.py
# Output: ✅ Ingested 15 documents
```

### 6. Start Backend API

```bash
# From backend/ directory
uvicorn app.main:app --reload --port 8000

# API docs at: http://localhost:8000/docs
# Health check: http://localhost:8000/health
```

### 7. Open Frontend UI

```bash
# Simply open in browser:
open frontend/index.html

# Or serve with Python:
cd frontend && python -m http.server 3000
# Then open: http://localhost:3000
```

---

## 📁 Project Structure

```
enterprise-rag/
├── docker-compose.yml          # Qdrant + Postgres + Redis
├── .env.example                # Environment template
│
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py             # FastAPI app + all routes
│   │   ├── core/
│   │   │   └── config.py       # Pydantic settings
│   │   ├── models/
│   │   │   └── schemas.py      # Request/Response models
│   │   ├── security/
│   │   │   └── guardrails.py   # 9-layer security pipeline
│   │   ├── cache/
│   │   │   └── redis_cache.py  # 5-tier Redis cache
│   │   └── pipeline/
│   │       ├── rag_graph.py    # LangGraph state machine
│   │       ├── vectorstore.py  # Qdrant hybrid search + RRF
│   │       ├── reranker.py     # Cross-encoder reranker
│   │       └── llm.py          # Groq client
│   └── scripts/
│       ├── init.sql            # PostgreSQL schema + sample data
│       └── seed_docs.py        # Seed Qdrant with K8s docs
│
└── frontend/
    └── index.html              # Complete React UI (single file)
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/auth/login` | Get JWT token |
| POST | `/query` | Main RAG query endpoint |
| GET | `/sql/pending/{id}` | Get pending SQL for HITL |
| POST | `/sql/approve` | Approve/reject SQL |
| POST | `/ingest` | Add docs to Qdrant |
| GET | `/metrics` | Query analytics |
| GET | `/cache/stats` | Cache hit rates |
| GET | `/health` | Service health check |
| GET | `/collection/info` | Qdrant collection info |
| GET | `/docs` | Swagger UI |

---

## 📚 Course Section Mapping

| Section | Topic | Files |
|---|---|---|
| 1 | Project Intro | README, docker-compose.yml |
| 2 | Skeleton + Evals | backend/app/main.py, requirements.txt |
| 3 | Basic RAG | pipeline/vectorstore.py, pipeline/llm.py |
| 4 | Hybrid Search | vectorstore.py → hybrid_search() |
| 5 | ReRanking | pipeline/reranker.py |
| 6 | HyDE | rag_graph.py → hyde() node |
| 7 | CRAG | rag_graph.py → crag_grader() node |
| 8 | Self-RAG | rag_graph.py → self_rag_reflect() node |
| 9 | Text2SQL + LangGraph | rag_graph.py → SQL branch + HITL |
| 10 | Caching | cache/redis_cache.py |
| 11 | Security & Guardrails | security/guardrails.py |
| 12 | Source Code | This entire repo |

---

## 🧪 Test Queries

```bash
# RAG query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What causes CrashLoopBackOff and how to fix it?"}'

# SQL query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How many pods are in CrashLoopBackOff status?"}'

# Hybrid
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Show me incidents for pods with high CPU usage"}'
```

---

## ⚙️ Configuration Tuning

```env
# More aggressive caching
CRAG_RELEVANCE_THRESHOLD=0.6   # lower = less web fallback
SELF_RAG_SCORE_THRESHOLD=0.75  # lower = fewer regenerations
TOP_K_RETRIEVAL=15             # more candidates
TOP_K_RERANK=7                 # more reranked results

# Rate limits
RATE_LIMIT_PER_MINUTE=30       # increase for heavy use
TOKEN_BUDGET_PER_DAY=200000    # increase budget
```

---

## 🐛 Troubleshooting

**Groq rate limit**: Switch to `llama-3.1-8b-instant` for faster/lighter queries  
**Slow embeddings**: First run downloads models (~200MB), subsequent runs use cache  
**Qdrant empty**: Run `python scripts/seed_docs.py` to populate knowledge base  
**Redis offline**: Cache gracefully degrades, queries still work without it  
**PostgreSQL connection**: Check `POSTGRES_URL` in `.env`, ensure Docker is running
