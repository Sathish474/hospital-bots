"""Token-based API cost estimates for individual chat turns."""

from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable

MILLION = Decimal(1_000_000)


@dataclass(frozen=True)
class ModelRates:
    input_per_million: Decimal
    output_per_million: Decimal
    cached_input_per_million: Decimal


@dataclass(frozen=True)
class ChatUsage:
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    model_calls: int
    complete: bool


@dataclass(frozen=True)
class CostEstimate:
    chat_usd: Decimal | None
    embedding_usd: Decimal | None
    total_usd: Decimal | None


_CHAT_RATES: dict[str, ModelRates] = {
    "gpt-4o-mini": ModelRates(Decimal("0.15"), Decimal("0.60"), Decimal("0.075")),
    "gpt-4o": ModelRates(Decimal("2.50"), Decimal("10.00"), Decimal("1.25")),
    "gpt-4.1-mini": ModelRates(Decimal("0.40"), Decimal("1.60"), Decimal("0.10")),
    "gpt-4.1": ModelRates(Decimal("2.00"), Decimal("8.00"), Decimal("0.50")),
}
_EMBEDDING_RATES: dict[str, Decimal] = {
    "text-embedding-3-small": Decimal("0.02"),
    "text-embedding-3-large": Decimal("0.13"),
    "text-embedding-ada-002": Decimal("0.10"),
}


def _as_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _price(value: str, setting: str) -> Decimal:
    try:
        price = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"{setting} must be a valid non-negative number") from error
    if not price.is_finite() or price < 0:
        raise ValueError(f"{setting} must be a valid non-negative number")
    return price


def _get_token_usage(message: Any) -> tuple[int, int, int] | None:
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        input_tokens = _as_int(usage.get("input_tokens"))
        output_tokens = _as_int(usage.get("output_tokens"))
        input_details = usage.get("input_token_details") or {}
        cached_tokens = next(
            (
                value
                for key in ("cache_read", "cached_tokens", "cache_read_tokens")
                if (value := _as_int(input_details.get(key))) is not None
            ),
            0,
        )
        if input_tokens is not None and output_tokens is not None:
            return input_tokens, output_tokens, cached_tokens or 0

    metadata = getattr(message, "response_metadata", None) or {}
    if isinstance(metadata, dict):
        raw_usage = metadata.get("token_usage") or metadata.get("usage") or {}
        if isinstance(raw_usage, dict):
            input_tokens = next(
                (
                    value
                    for key in ("prompt_tokens", "input_tokens")
                    if (value := _as_int(raw_usage.get(key))) is not None
                ),
                None,
            )
            output_tokens = next(
                (
                    value
                    for key in ("completion_tokens", "output_tokens")
                    if (value := _as_int(raw_usage.get(key))) is not None
                ),
                None,
            )
            cached_tokens = _as_int(
                (raw_usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            )
            if input_tokens is not None and output_tokens is not None:
                return input_tokens, output_tokens, cached_tokens or 0
    return None


def aggregate_chat_usage(messages: Iterable[Any]) -> ChatUsage:
    input_tokens = output_tokens = cached_input_tokens = model_calls = 0
    complete = True
    for message in messages:
        if getattr(message, "type", None) != "ai":
            continue
        model_calls += 1
        usage = _get_token_usage(message)
        if usage is None:
            complete = False
            continue
        message_input, message_output, message_cached = usage
        input_tokens += message_input
        output_tokens += message_output
        cached_input_tokens += message_cached

    return ChatUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=min(cached_input_tokens, input_tokens),
        model_calls=model_calls,
        complete=complete and model_calls > 0,
    )


def _chat_rates(model: str) -> ModelRates | None:
    input_override = os.getenv("OPENAI_CHAT_INPUT_PRICE_PER_MILLION")
    output_override = os.getenv("OPENAI_CHAT_OUTPUT_PRICE_PER_MILLION")
    cached_override = os.getenv("OPENAI_CHAT_CACHED_INPUT_PRICE_PER_MILLION")
    if input_override is not None or output_override is not None:
        if input_override is None or output_override is None:
            raise ValueError(
                "Set both OPENAI_CHAT_INPUT_PRICE_PER_MILLION and "
                "OPENAI_CHAT_OUTPUT_PRICE_PER_MILLION to override chat pricing"
            )
        input_price = _price(
            input_override, "OPENAI_CHAT_INPUT_PRICE_PER_MILLION"
        )
        output_price = _price(
            output_override, "OPENAI_CHAT_OUTPUT_PRICE_PER_MILLION"
        )
        cached_price = (
            _price(cached_override, "OPENAI_CHAT_CACHED_INPUT_PRICE_PER_MILLION")
            if cached_override is not None
            else input_price
        )
        return ModelRates(input_price, output_price, cached_price)

    for known_model, rates in _CHAT_RATES.items():
        if model == known_model or model.startswith(f"{known_model}-"):
            return rates
    return None


def _embedding_rate(model: str) -> Decimal | None:
    override = os.getenv("OPENAI_EMBEDDING_PRICE_PER_MILLION")
    if override is not None:
        return _price(override, "OPENAI_EMBEDDING_PRICE_PER_MILLION")
    for known_model, rate in _EMBEDDING_RATES.items():
        if model == known_model or model.startswith(f"{known_model}-"):
            return rate
    return None


def estimate_cost(
    chat_model: str,
    chat_usage: ChatUsage,
    embedding_model: str,
    embedding_queries: int,
    embedding_tokens: int | None,
) -> CostEstimate:
    chat_rates = _chat_rates(chat_model)
    chat_cost: Decimal | None = None
    if chat_usage.complete and chat_rates is not None:
        uncached_input = max(
            0, chat_usage.input_tokens - chat_usage.cached_input_tokens
        )
        chat_cost = (
            Decimal(uncached_input) * chat_rates.input_per_million
            + Decimal(chat_usage.cached_input_tokens)
            * chat_rates.cached_input_per_million
            + Decimal(chat_usage.output_tokens) * chat_rates.output_per_million
        ) / MILLION

    if embedding_queries == 0:
        embedding_cost: Decimal | None = Decimal(0)
    else:
        embedding_rate = _embedding_rate(embedding_model)
        embedding_cost = (
            Decimal(embedding_tokens) * embedding_rate / MILLION
            if embedding_tokens is not None and embedding_rate is not None
            else None
        )

    total = (
        chat_cost + embedding_cost
        if chat_cost is not None and embedding_cost is not None
        else None
    )
    return CostEstimate(
        chat_usd=chat_cost,
        embedding_usd=embedding_cost,
        total_usd=total,
    )
