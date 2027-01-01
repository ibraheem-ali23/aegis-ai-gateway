import json
from decimal import Decimal
from typing import Any

import httpx
import pytest
from conftest import GatewayFactory, LogReader, Upstreams

from aegis_ai.pricing import DEFAULT_PRICING

CHAT_URL = "/v1/chat/completions"
COST_HEADER = "X-Aegis-Cost-USD"
MESSAGES = [{"role": "user", "content": "Hello"}]


def openai_reply(model: str, usage: dict[str, Any] | None) -> httpx.Response:
    return httpx.Response(
        200, json={"model": model, "choices": [{"message": {"content": "Hi"}}], "usage": usage}
    )


def openai_usage(prompt: int, completion: int, cached: int | None = None) -> dict[str, Any]:
    details = {} if cached is None else {"prompt_tokens_details": {"cached_tokens": cached}}
    return {"prompt_tokens": prompt, "completion_tokens": completion, **details}


GEMINI_REPLY = httpx.Response(
    200,
    json={
        "candidates": [{"content": {"parts": [{"text": "Hi"}]}}],
        "modelVersion": "gemini-3.6-flash",
        "usageMetadata": {
            "promptTokenCount": 100,
            "cachedContentTokenCount": 40,
            "candidatesTokenCount": 10,
            "thoughtsTokenCount": 10,
        },
    },
)
OLLAMA_REPLY = httpx.Response(
    200, json={"message": {"content": "Hi"}, "prompt_eval_count": 100, "eval_count": 10}
)


@pytest.mark.parametrize(
    ("provider", "reply", "header", "cached"),
    [
        ("openai", openai_reply("gpt-6-luna", openai_usage(1000, 200, 400)), "0.000164", 400),
        ("openai", openai_reply("gpt-6.2-sol", openai_usage(1000, 200)), "0.004000", 0),
        # Small amounts are still written out.
        ("openai", openai_reply("gpt-6-luna-2026-10-01", openai_usage(45, 0)), "0.0000045", 0),
        ("openai", openai_reply("gpt-6-luna", openai_usage(1, 0, 1)), "0.00000001", 1),
        ("openai", openai_reply("gpt-6-luna", openai_usage(272_001, 0)), "0.0544002", 0),
        ("gemini", GEMINI_REPLY, "0.000246", 40),
        ("ollama", OLLAMA_REPLY, "0.000000", 0),
    ],
)
def test_cost_is_sent_and_logged(
    start_gateway: GatewayFactory,
    upstreams: Upstreams,
    read_logs: LogReader,
    provider: str,
    reply: httpx.Response,
    header: str,
    cached: int,
) -> None:
    upstreams.outcomes[provider] = [reply]

    response = start_gateway().post(
        CHAT_URL, json={"messages": MESSAGES}, headers={"X-Aegis-Provider": provider}
    )

    assert response.headers[COST_HEADER] == header
    usage = response.json()["usage"]
    assert usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) == cached
    (entry,) = read_logs()
    assert entry["cost_known"] is True
    assert entry["cached_tokens"] == cached
    assert entry["total_tokens"] == usage["total_tokens"]
    assert isinstance(entry["cost_usd"], float)
    assert Decimal(repr(entry["cost_usd"])) == Decimal(header)


def test_mock_is_free(start_gateway: GatewayFactory, read_logs: LogReader) -> None:
    response = start_gateway(default_provider="mock").post(CHAT_URL, json={"messages": MESSAGES})

    assert response.headers[COST_HEADER] == "0.000000"
    (entry,) = read_logs()
    assert (entry["cost_known"], entry["cost_usd"]) == (True, 0.0)


@pytest.mark.parametrize(
    "reply",
    [
        openai_reply("my-deployment", openai_usage(1000, 200)),
        openai_reply("gpt-6-luna", None),
    ],
    ids=["unknown-model", "unknown-usage"],
)
def test_unknown_cost_is_not_reported_as_zero(
    start_gateway: GatewayFactory, upstreams: Upstreams, read_logs: LogReader, reply: httpx.Response
) -> None:
    upstreams.outcomes["openai"] = [reply]

    response = start_gateway().post(CHAT_URL, json={"messages": MESSAGES})

    assert response.status_code == 200
    assert COST_HEADER not in response.headers
    assert ("usage" in response.json()) is (reply.json()["usage"] is not None)
    (entry,) = read_logs()
    assert entry["cost_known"] is False
    assert "cost_usd" not in entry


def test_fallback_is_charged_at_its_own_price(
    start_gateway: GatewayFactory, upstreams: Upstreams
) -> None:
    upstreams.outcomes["openai"] = [httpx.Response(503)]
    upstreams.outcomes["gemini"] = [GEMINI_REPLY]

    response = start_gateway().post(CHAT_URL, json={"model": "fast", "messages": MESSAGES})

    assert response.headers["X-Aegis-Provider"] == "gemini"
    assert response.headers[COST_HEADER] == "0.000246"


def test_failed_requests_and_streams_have_no_cost_header(
    start_gateway: GatewayFactory, upstreams: Upstreams
) -> None:
    upstreams.outcomes["openai"] = [httpx.Response(400)]
    client = start_gateway()

    assert COST_HEADER not in client.post(CHAT_URL, json={"messages": MESSAGES}).headers
    stream = client.post(
        CHAT_URL,
        json={"messages": MESSAGES, "stream": True},
        headers={"X-Aegis-Provider": "mock"},
    )
    assert stream.status_code == 200
    assert COST_HEADER not in stream.headers


def test_overrides_change_the_cost(start_gateway: GatewayFactory, upstreams: Upstreams) -> None:
    upstreams.outcomes["openai"] = [openai_reply("my-deployment", openai_usage(1000, 200))]
    prices = {"my-deployment": {"input_per_1m": 1, "output_per_1m": 2}}

    response = start_gateway(pricing_overrides_json=json.dumps(prices)).post(
        CHAT_URL, json={"messages": MESSAGES}
    )

    assert response.headers[COST_HEADER] == "0.001400"


def test_price_list(start_gateway: GatewayFactory) -> None:
    response = start_gateway().get("/v1/pricing")

    assert response.status_code == 200
    body = response.json()
    assert {key: value for key, value in body.items() if key != "models"} == {
        "currency": "USD",
        "unit": "per_1m_tokens",
        "effective_date": "2027-01-01",
        "count": len(DEFAULT_PRICING),
    }
    names = [(entry["provider"], entry["model"]) for entry in body["models"]]
    assert names == sorted((entry.provider, entry.model) for entry in DEFAULT_PRICING)
    models = {entry["model"]: entry for entry in body["models"]}
    assert models["gpt-6-luna"] == {
        "provider": "openai",
        "model": "gpt-6-luna",
        "input_per_1m": "0.10",
        "cached_input_per_1m": "0.01",
        "output_per_1m": "0.50",
        "long_context_threshold": 272000,
        "long_context_input_multiplier": "2.0",
        "long_context_output_multiplier": "1.5",
        "is_free_local": False,
        "effective_date": "2027-01-01",
    }
    assert models["gemini-3.6-flash"]["long_context_threshold"] is None


@pytest.mark.parametrize(
    ("provider", "count"), [("openai", 8), ("OpenAI", 8), ("gemini", 10), ("ollama", 1), ("x", 0)]
)
def test_price_list_of_one_provider(
    start_gateway: GatewayFactory, provider: str, count: int
) -> None:
    body = start_gateway().get("/v1/pricing", params={"provider": provider}).json()

    assert body["count"] == len(body["models"]) == count
    assert {entry["provider"] for entry in body["models"]} <= {provider.lower()}


def test_price_list_shows_overrides(start_gateway: GatewayFactory) -> None:
    prices = {"gpt-6-luna": {"input_per_1m": 1e-7, "output_per_1m": 2}}
    client = start_gateway(pricing_overrides_json=json.dumps(prices))

    body = client.get("/v1/pricing?provider=openai").json()

    (entry,) = [entry for entry in body["models"] if entry["model"] == "gpt-6-luna"]
    assert body["count"] == 8
    assert entry["input_per_1m"] == entry["cached_input_per_1m"] == "0.0000001"


def test_api_documentation(start_gateway: GatewayFactory) -> None:
    schema = start_gateway().get("/openapi.json").json()

    responses = schema["paths"]["/v1/pricing"]["get"]["responses"]
    assert set(responses) == {"200", "default"}
    price = schema["components"]["schemas"]["ModelPricingResponse"]["properties"]["input_per_1m"]
    assert price["type"] == "string"
