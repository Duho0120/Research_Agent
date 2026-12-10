"""Versioned estimates using standard API prices, separate from invoice totals."""
from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from typing import Any


PRICING_DATE = "2026-11-16"
REFERENCE_KRW_PER_USD = "1400"
# USD per million tokens: ordinary input, cached input, cache write, output.
MODEL_RATES = {
    "gpt-5": ("1.25", "0.125", "1.25", "10"),
    "gpt-5-2025-08-07": ("1.25", "0.125", "1.25", "10"),
    "gpt-5.6-luna": ("0.20", "0.02", "0.25", "1.20"),
    "gpt-6.1-sol": ("2", "0.10", "2.50", "10"),
    "gpt-6-luna": ("0.10", "0.01", "0.125", "0.50"),
}
LONG_CONTEXT_MODELS = {"gpt-5.6-luna", "gpt-6.1-sol", "gpt-6-luna"}
PRICE_SOURCES = {
    "gpt-5": "https://developers.openai.com/api/docs/models/gpt-5",
    "gpt-5.6-luna": "https://developers.openai.com/api/docs/models/gpt-5.6-luna",
    "gpt-6.1-sol": "https://developers.openai.com/api/docs/models/gpt-6.1-sol",
    "gpt-6-luna": "https://developers.openai.com/api/docs/models/gpt-6-luna",
}
PROVIDER_LABELS = {
    "openai_responses": "OpenAI Responses API", "openai": "OpenAI API",
    "anthropic_messages": "Anthropic Messages API", "anthropic": "Anthropic API",
}


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def estimate_call_cost(row: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"usd": None, "assumptions": [], "reason": None}
    provider = row.get("provider")
    model = row.get("model")
    rates = MODEL_RATES.get(model)
    if provider not in {"openai", "openai_responses"} or rates is None:
        return {**result, "reason": "API·모델 단가 미등록"}
    if row.get("service_tier") not in {None, "default", "standard"}:
        return {**result, "reason": "API 서비스 등급 단가 미등록"}
    inputs, outputs = row.get("input_tokens"), row.get("output_tokens")
    if not _count(inputs) or not _count(outputs):
        return {**result, "reason": "입력·출력 사용량 미기록"}
    cached, written = row.get("cached_input_tokens"), row.get("cache_write_tokens")
    if cached is None:
        cached = 0
        result["assumptions"].append("캐시 읽기 미기록: 할인 미적용")
    if written is None:
        written = 0
        if model in LONG_CONTEXT_MODELS:
            result["assumptions"].append("캐시 생성 미기록: 일반 입력 단가 적용")
    if not _count(cached) or not _count(written) or cached + written > inputs:
        return {**result, "reason": "캐시 사용량 불일치"}
    input_rate, cached_rate, write_rate, output_rate = map(Decimal, rates)
    long_context = model in LONG_CONTEXT_MODELS and inputs > 272000
    if long_context:
        input_rate *= 2
        cached_rate *= 2
        write_rate *= 2
        output_rate *= Decimal("1.5")
    cost = ((inputs - cached - written) * input_rate + cached * cached_rate
            + written * write_rate + outputs * output_rate) / Decimal(1000000)
    result.update({
        "usd": str(cost), "long_context": long_context,
        "rates_per_million": {"input": str(input_rate), "cached_input": str(cached_rate),
                              "cache_write": str(write_rate), "output": str(output_rate)},
    })
    return result


def estimate_trial_cost(rows: list[dict[str, Any]], previous: dict[str, Any] | None = None) -> dict[str, Any]:
    fields = ("provider", "model", "call_type", "input_tokens", "output_tokens",
              "cached_input_tokens", "cache_write_tokens", "service_tier")
    signature = [{key: row.get(key) for key in fields} for row in rows]
    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    if previous and previous.get("usage_fingerprint") == fingerprint:
        return previous
    calls = [estimate_call_cost(row) for row in rows]
    known = [Decimal(call["usd"]) for call in calls if call["usd"] is not None]
    return {
        "usage_fingerprint": fingerprint, "pricing_date": PRICING_DATE,
        "pricing_basis": "standard_api", "currency": "USD",
        "reference_krw_per_usd": REFERENCE_KRW_PER_USD,
        "sources": PRICE_SOURCES, "calls": calls,
        "priced_usd": str(sum(known, Decimal(0))) if known else None,
        "unpriced_calls": len(calls) - len(known),
    }
