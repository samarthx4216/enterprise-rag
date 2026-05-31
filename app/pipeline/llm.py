from typing import Optional
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from app.core.config import settings
import structlog

logger = structlog.get_logger()


def get_llm(temperature: float = 0.1) -> ChatGroq:
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=temperature,
        max_tokens=1024,
    )


async def llm_invoke(system: str, user: str, temperature: float = 0.1) -> str:
    llm = get_llm(temperature)
    messages = [
        SystemMessage(content=system),
        HumanMessage(content=user)
    ]
    try:
        response = await llm.ainvoke(messages)
        return response.content
    except Exception as e:
        logger.error("groq_error", error=str(e))
        raise


async def llm_health() -> bool:
    try:
        llm = get_llm()
        await llm.ainvoke([HumanMessage(content="ping")])
        return True
    except Exception:
        return False