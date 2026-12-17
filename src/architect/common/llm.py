"""The only module that talks to a language model."""

from collections.abc import Sequence
from typing import TypeVar

import httpx
from google.genai.errors import APIError
from langchain_core.exceptions import LangChainException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ValidationError

from architect.common.config import Settings
from architect.common.observability import log_event, timed

_PROVIDER_ERRORS = (LangChainException, APIError, httpx.HTTPError)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMError(RuntimeError):
    """The model could not be reached or did not return a usable answer."""


def build_chat_model(
    settings: Settings, transport: httpx.BaseTransport | None = None
) -> BaseChatModel:
    """Create a Gemini client. `transport` lets tests answer requests without a network.

    The SDK retries timeouts, 429 and 5xx with exponential backoff. The rate limiter is shared by
    all threads that use this client. Temperature is left alone, as Google advises for Gemini 3.
    """
    burst = min(5, settings.requests_per_minute)
    limiter = InMemoryRateLimiter(
        requests_per_second=settings.requests_per_minute / 60, max_bucket_size=burst
    )
    limiter.available_tokens = burst  # start full, so the first requests do not wait
    return ChatGoogleGenerativeAI(
        model=settings.model,
        api_key=settings.api_key,
        timeout=settings.timeout_seconds,
        max_retries=settings.max_retries,
        thinking_level="low",
        rate_limiter=limiter,
        client_args={"transport": transport} if transport else None,
    )


def call_model(model: Runnable, messages: Sequence[BaseMessage], *, purpose: str) -> AIMessage:
    """Call the model, log latency and token usage, and normalise provider errors."""
    with timed("llm_call", purpose=purpose) as fields:
        try:
            response = model.invoke(list(messages))
        except _PROVIDER_ERRORS as exc:
            raise LLMError(f"{purpose}: {_describe(exc)}") from exc
        usage = response.usage_metadata or {}
        fields["input_tokens"] = usage.get("input_tokens")
        fields["output_tokens"] = usage.get("output_tokens")
    return response


def _describe(error: Exception) -> str:
    """Name the cause without the provider's message, which can echo request data."""
    cause: BaseException | None = error
    while cause is not None:
        if isinstance(cause, APIError):
            return f"HTTP {cause.code} {cause.status or ''}".strip()
        cause = cause.__cause__
    return type(error).__name__


def ask_text(model: BaseChatModel, system: str, user: str, *, purpose: str) -> str:
    response = call_model(model, [SystemMessage(system), HumanMessage(user)], purpose=purpose)
    text = response.text.strip()
    if not text:
        raise LLMError(f"{purpose}: empty response")
    return text


def ask_structured(
    model: BaseChatModel,
    system: str,
    user: str,
    schema: type[SchemaT],
    *,
    purpose: str,
    attempts: int = 2,
) -> SchemaT:
    """Ask for JSON, validate it, and show the model its error once if it is invalid."""
    instructions = (
        f"{system}\n\nReply with one JSON object that matches this JSON schema:\n"
        f"{schema.model_json_schema()}"
    )
    messages: list[BaseMessage] = [SystemMessage(instructions), HumanMessage(user)]
    json_model = model.bind(response_format={"type": "json_object"})
    for attempt in range(1, attempts + 1):
        response = call_model(json_model, messages, purpose=purpose)
        try:
            return schema.model_validate_json(response.text)
        except ValidationError as exc:
            log_event("llm_invalid_json", purpose=purpose, attempt=attempt)
            messages += [
                AIMessage(response.text or "(empty)"),
                HumanMessage(f"That was not valid: {exc}\nReturn only the corrected JSON object."),
            ]
    raise LLMError(f"{purpose}: no valid JSON after {attempts} attempts")
