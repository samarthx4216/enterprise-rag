import hashlib
import json
from typing import Optional, Any
from enum import Enum

import redis
from app.core.config import settings
import structlog

logger = structlog.get_logger()


class CacheTier(str, Enum):
    EMBEDDING = "emb"
    INTENT    = "intent"
    SQL_GEN   = "sqlgen"
    SQL_RESULT = "sqlres"
    ANSWER    = "answer"


TTL_MAP = {
    CacheTier.EMBEDDING:   7 * 24 * 3600,  # 7 din
    CacheTier.INTENT:      24 * 3600,       # 24 ghante
    CacheTier.SQL_GEN:     15 * 60,         # 15 min
    CacheTier.SQL_RESULT:  15 * 60,         # 15 min
    CacheTier.ANSWER:      3600,            # 1 ghanta
}

_redis_client: Optional[redis.Redis] = None
_stats = {
    "hits": 0,
    "misses": 0,
    "by_tier": {t: {"hits": 0, "misses": 0} for t in CacheTier}
}


def get_redis() -> Optional[redis.Redis]:
    global _redis_client
    if _redis_client is None:
        try:
            _redis_client = redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=2
            )
            _redis_client.ping()
        except Exception as e:
            logger.warning("redis_unavailable", error=str(e))
            _redis_client = None
    return _redis_client


def make_key(tier: CacheTier, *parts: str) -> str:
    raw = ":".join(str(p) for p in parts)
    h = hashlib.sha256(raw.encode()).hexdigest()[:32]
    return f"rag:{tier.value}:{h}"


def cache_get(tier: CacheTier, *key_parts: str) -> Optional[Any]:
    r = get_redis()
    if not r:
        return None
    key = make_key(tier, *key_parts)
    try:
        val = r.get(key)
        if val:
            _stats["hits"] += 1
            _stats["by_tier"][tier]["hits"] += 1
            return json.loads(val)
        _stats["misses"] += 1
        _stats["by_tier"][tier]["misses"] += 1
    except Exception as e:
        logger.warning("cache_get_error", error=str(e))
    return None


def cache_set(tier: CacheTier, value: Any, *key_parts: str) -> bool:
    r = get_redis()
    if not r:
        return False
    key = make_key(tier, *key_parts)
    try:
        r.setex(key, TTL_MAP[tier], json.dumps(value))
        return True
    except Exception as e:
        logger.warning("cache_set_error", error=str(e))
        return False


def cache_stats() -> dict:
    total = _stats["hits"] + _stats["misses"]
    return {
        "total_requests": total,
        "hits": _stats["hits"],
        "misses": _stats["misses"],
        "hit_rate": round(_stats["hits"] / total * 100, 1) if total > 0 else 0,
        "by_tier": {
            tier.value: {
                **_stats["by_tier"][tier],
                "ttl_seconds": TTL_MAP[tier],
            }
            for tier in CacheTier
        },
    }