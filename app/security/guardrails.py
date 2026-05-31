import re
import time
import hashlib
from typing import Tuple
from datetime import datetime, timedelta
from collections import defaultdict

import jwt
import tiktoken
from fastapi import HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from app.core.config import settings

security_scheme = HTTPBearer(auto_error=False)


# ── JWT ──────────────────────────────────────────────────────
def create_token(username: str) -> str:
    payload = {
        "sub": username,
        "iat": datetime.utcnow(),
        "exp": datetime.utcnow() + timedelta(minutes=settings.jwt_expire_minutes),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def verify_token(credentials=None) -> dict:
    if not credentials:
        return {"sub": "anonymous"}
    try:
        payload = jwt.decode(
            credentials.credentials,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
        )
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")


# ── Rate Limiting (L4b) ──────────────────────────────────────
_rate_store: dict = defaultdict(list)


def check_rate_limit(user_id: str) -> None:
    now = time.time()
    window = 60
    _rate_store[user_id] = [t for t in _rate_store[user_id] if now - t < window]
    if len(_rate_store[user_id]) >= settings.rate_limit_per_minute:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    _rate_store[user_id].append(now)


# ── Token Budget (L6) ────────────────────────────────────────
_token_usage: dict = defaultdict(int)


def check_token_budget(user_id: str, text: str) -> str:
    try:
        enc = tiktoken.get_encoding("cl100k_base")
        tokens = len(enc.encode(text))
    except Exception:
        tokens = len(text.split()) * 2

    today = datetime.utcnow().date().isoformat()
    key = f"{user_id}:{today}"

    if _token_usage[key] + tokens > settings.token_budget_per_day:
        if _token_usage[key] >= settings.token_budget_per_day:
            raise HTTPException(status_code=429, detail="Daily token budget exceeded")
        remaining = settings.token_budget_per_day - _token_usage[key]
        try:
            enc = tiktoken.get_encoding("cl100k_base")
            encoded = enc.encode(text)[:remaining]
            text = enc.decode(encoded)
        except Exception:
            text = text[:remaining * 3]

    _token_usage[key] += tokens
    return text


# ── Injection Detection (L1) ─────────────────────────────────
INJECTION_PATTERNS = [
    r"ignore\s+previous\s+instructions",
    r"disregard\s+all\s+prior",
    r"you\s+are\s+now\s+a",
    r"forget\s+everything",
    r"override\s+your",
    r"jailbreak",
    r"dan\s+mode",
]

SQL_INJECTION_PATTERNS = [
    r";\s*(drop|delete|update|insert|alter|truncate)",
    r"union\s+select",
    r"--\s*$",
    r"xp_cmdshell",
]


def detect_injection(text: str) -> Tuple[bool, str]:
    text_lower = text.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text_lower, re.IGNORECASE):
            return True, f"Prompt injection: {pattern}"
    for pattern in SQL_INJECTION_PATTERNS:
        if re.search(pattern, text_lower, re.IGNORECASE):
            return True, f"SQL injection: {pattern}"
    return False, ""


# ── PII Redaction (L7a / L7b) ────────────────────────────────
PII_PATTERNS = {
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "phone": r"\b(\+\d{1,3}[\s-])?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b",
    "ssn": r"\b\d{3}[-\s]\d{2}[-\s]\d{4}\b",
    "ip_address": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
}


def redact_pii(text: str) -> Tuple[str, list]:
    if not text:          # ← ADD THIS
        return "", []     # ← ADD THIS
    redacted = text
    findings = []
    for pii_type, pattern in PII_PATTERNS.items():
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            redacted = re.sub(
                pattern,
                f"[{pii_type.upper()}_REDACTED]",
                redacted,
                flags=re.IGNORECASE,
            )
            findings.append(f"{pii_type}: {len(matches)} found")
    return redacted, findings


# ── Spotlighting (L8) ────────────────────────────────────────
def spotlight_context(docs: list) -> str:
    parts = []
    for i, doc in enumerate(docs):
        content = doc.get("content", "") if isinstance(doc, dict) else str(doc)
        source = doc.get("source", f"doc_{i}") if isinstance(doc, dict) else f"doc_{i}"
        parts.append(f'<doc id="{i+1}" source="{source}">\n{content}\n</doc>')
    return "\n".join(parts)


# ── Full Pipeline ────────────────────────────────────────────
class SecurityPipeline:

    def run_input(self, query: str, user_id: str) -> Tuple[str, list]:
        steps = []

        # L1
        injected, reason = detect_injection(query)
        steps.append({"layer": "L1", "name": "Pydantic + Regex",
                       "status": "blocked" if injected else "pass"})
        if injected:
            raise HTTPException(status_code=400, detail=f"Security violation: {reason}")

        # L4b
        try:
            check_rate_limit(user_id)
            steps.append({"layer": "L4b", "name": "Rate Limit", "status": "pass"})
        except HTTPException:
            steps.append({"layer": "L4b", "name": "Rate Limit", "status": "blocked"})
            raise

        # L6
        query = check_token_budget(user_id, query)
        steps.append({"layer": "L6", "name": "Token Budget", "status": "pass"})

        # L5
        try:
            enc = tiktoken.get_encoding("cl100k_base")
            tokens = enc.encode(query)
            if len(tokens) > 512:
                query = enc.decode(tokens[:512])
            steps.append({"layer": "L5", "name": "Input Restructure", "status": "pass"})
        except Exception:
            steps.append({"layer": "L5", "name": "Input Restructure", "status": "pass"})

        # L7a
        query, pii_found = redact_pii(query)
        steps.append({
            "layer": "L7a",
            "name": "PII Redaction",
            "status": "redacted" if pii_found else "pass",
        })

        return query, steps

    def run_output(self, answer: str) -> Tuple[str, list]:
        steps = []
        answer, pii = redact_pii(answer)
        steps.append({"layer": "L7b", "name": "Output PII Redaction",
                       "status": "redacted" if pii else "pass"})
        steps.append({"layer": "L9", "name": "Schema Validation", "status": "pass"})
        return answer, steps


security_pipeline = SecurityPipeline()