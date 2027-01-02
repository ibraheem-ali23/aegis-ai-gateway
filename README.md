# AegisAI

AegisAI is a gateway that sits between applications and LLM providers. Clients talk to one HTTP API;
the gateway decides which model serves the request, what happens when a provider fails, whether a
cached answer is good enough, and what is allowed in and out.

It runs as a standalone service next to any application that speaks the OpenAI chat completions
format, regardless of language. Provider keys, prompts, and responses stay inside the deployment
except for the calls to the providers you enable.

The project is in early development. Chat completions work today against OpenAI, Gemini, Ollama, and
an offline mock provider. The components marked as planned below are being built on top of that.

## Architecture

```
client ──> auth ──> input guardrails ──> semantic cache ──> router ──> provider adapters
                                                                              │
client <── telemetry <── output guardrails <── retry, fallback, circuit breaker
```

| Component | Responsibility | Status |
| --- | --- | --- |
| Service core | Typed settings, health endpoint, application setup | Available |
| Chat completions API | OpenAI-compatible endpoint with tool calls and JSON output | Available |
| Provider adapters | `mock`, `openai`, `ollama`, and `gemini` behind one schema, with per-provider model mapping | Available |
| Provider selection | Default provider from configuration, or per request with the `X-Aegis-Provider` header | Available |
| Retry and fallback | Exponential backoff, an ordered chain of providers, and a deadline for the whole request | Available |
| Circuit breaker | Stop calling a provider that keeps failing until it recovers | Available |
| Privacy default | No prompt or response text in logs or error messages | Available |
| Streaming | Server-sent events for `"stream": true`, with fallback until the first chunk | Available |
| Cost tracking | Exact cost in USD of every completion, from a price list that can be overridden | Available |
| Request tracing and logs | An `X-Request-ID` for every request, and structured logs that carry it | Available |
| Complexity classifier | Rate each request as simple, medium, or complex in English and Arabic; observed only, routing does not use it yet | Available |
| Cost-aware and shadow routing | Send each request to the cheapest suitable model, and compare models on mirrored traffic | Planned |
| Semantic cache | Reuse responses for equivalent prompts, isolated per tenant | Planned |
| Reversible PII vault and sovereign routing | Replace PII with placeholders and restore it in the reply, or keep sensitive requests on local models | Planned |
| Bilingual guardrails | Detect prompt injection and regional PII in Arabic and English | Planned |
| Tool-call policy firewall | Check tool calls against an allowlist before returning them | Planned |
| JSON auto-repair | Fix malformed JSON output from smaller models | Planned |
| Virtual keys, rate limits, and budgets | Authenticate tenants and cap their usage | Planned |
| Telemetry and dashboard | Tokens, cost, latency, and cache metrics without storing prompt text | Planned |
| Eval harness | Score routing, cache, and guardrail changes against fixed datasets to catch regressions | Planned |

## Local setup

Requires Python 3.12 or newer.

```bash
git clone https://github.com/ibraheem-ali23/aegis-ai-gateway.git
cd aegis-ai-gateway
python -m venv .venv
```

Activate the environment:

```bash
source .venv/bin/activate      # Linux / macOS
.venv\Scripts\activate         # Windows
```

Install the package with its development dependencies:

```bash
pip install -e ".[dev]"
```

### Configuration

Settings are read from environment variables or a local `.env` file. Copy `.env.example` to `.env`
to override the defaults.

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_NAME` | `aegis-ai-gateway` | Service name reported by the API |
| `APP_ENV` | `development` | Deployment environment |
| `LOG_LEVEL` | `INFO` | Least important level to log: `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL` |
| `LOG_FORMAT` | `json` | `json` for one JSON object per line, or `text` for reading logs during development |
| `LOG_PROMPTS` | `false` | Reserved for allowing prompt and response text in logs; it has no effect yet, and neither is ever logged |
| `DEFAULT_PROVIDER` | `mock` | Provider used when a request does not select one |
| `DEFAULT_MODEL` | `auto` | Model used when a request does not specify one; `auto` selects the provider's default |
| `PROVIDER_TIMEOUT_SECONDS` | `30.0` | Timeout for a single call to a provider |
| `STREAM_CHUNK_TIMEOUT_SECONDS` | `30.0` | Longest pause between two parts of a streamed reply, after its first part has arrived |
| `HTTP_MAX_CONNECTIONS` | `100` | Connections to all providers together, which limits the number of simultaneous upstream calls |
| `HTTP_MAX_KEEPALIVE_CONNECTIONS` | `20` | Idle connections kept open for reuse; not higher than `HTTP_MAX_CONNECTIONS` |
| `HTTP_POOL_TIMEOUT_SECONDS` | `5.0` | Time to wait for a free connection before the request fails with 503; keep it below `PROVIDER_TIMEOUT_SECONDS` |
| `RETRY_MAX_ATTEMPTS` | `3` | Attempts per provider, including the first one |
| `RETRY_BASE_DELAY_SECONDS` | `0.5` | Wait after the first failure; doubles with each further one |
| `RETRY_MAX_DELAY_SECONDS` | `8.0` | Upper limit for that wait |
| `RETRY_JITTER` | `true` | Randomize each wait between zero and its computed value |
| `REQUEST_TOTAL_DEADLINE_SECONDS` | `45.0` | Time limit for a request, including all retries and fallbacks; for a stream, until its first chunk |
| `FALLBACK_PROVIDERS` | `openai,gemini,ollama` | Providers tried in order when the default one fails; `none` disables fallback |
| `ALLOW_CLOUD_FALLBACK_FROM_LOCAL` | `false` | Let cloud providers take over when the default provider is local; see [Retries and fallback](#retries-and-fallback) |
| `CIRCUIT_BREAKER_FAILURE_THRESHOLD` | `5` | Failed requests in a row after which a provider is paused |
| `CIRCUIT_BREAKER_RECOVERY_TIMEOUT_SECONDS` | `30.0` | Length of that pause |
| `CIRCUIT_BREAKER_MAX_COOLDOWN_SECONDS` | `300.0` | Upper limit when the provider asks for a longer pause with `Retry-After`; not lower than the recovery timeout |
| `CIRCUIT_BREAKER_HALF_OPEN_MAX_CALLS` | `1` | Test requests allowed at the same time after the pause |
| `CIRCUIT_BREAKER_SUCCESS_THRESHOLD` | `1` | Test requests that must succeed in a row before the provider is used normally again |
| `OPENAI_API_KEY` | | Enables `openai` |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Any server with an OpenAI-compatible API |
| `OPENAI_DEFAULT_MODEL` | `gpt-6-luna` | |
| `GEMINI_API_KEY` | | Enables `gemini` |
| `GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta` | |
| `GEMINI_DEFAULT_MODEL` | `gemini-3.6-flash` | |
| `OLLAMA_BASE_URL` | | Enables `ollama`, for example `http://localhost:11434` |
| `OLLAMA_DEFAULT_MODEL` | `llama3.2` | Must be pulled on the Ollama host |
| `COMPLEXITY_CLASSIFIER_ENABLED` | `true` | Report the [complexity](#complexity) of every request in a header and in the logs |
| `COMPLEXITY_SIMPLE_MAX_SCORE` | `0.30` | Highest complexity score of a `simple` request; above 0 |
| `COMPLEXITY_MEDIUM_MAX_SCORE` | `0.65` | Highest score of a `medium` request; above the one for `simple` and below 1 |
| `PRICING_OVERRIDES_JSON` | | Prices that replace or extend the built-in ones; see [Cost](#cost) |

The gateway does not authenticate clients yet, so keep it on a private network once a provider key is
configured.

## Running the server

```bash
uvicorn aegis_ai.main:app --reload
```

The health check is at <http://127.0.0.1:8000/health> and the interactive API docs are at
<http://127.0.0.1:8000/docs>.

## API

| Endpoint | Description |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI-compatible chat completion, optionally streamed |
| `GET /v1/pricing` | Prices per model; `?provider=openai` shows only one provider |
| `GET /v1/providers` | Registered providers and the default one |
| `GET /v1/providers/health` | Circuit state of each provider; `?probe=true` also calls the providers |
| `GET /health` | Service status and version |

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello"}]}'
```

```json
{
  "id": "chatcmpl-5f0c6f1e0b7d4c0f9a51c7d0e4b2a913",
  "object": "chat.completion",
  "created": 1766620800,
  "model": "mock-gpt-4o-mini",
  "provider": "mock",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "Mock response to: Hello"},
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 1, "completion_tokens": 5, "total_tokens": 6}
}
```

Existing OpenAI clients only need a different base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Hello"}],
    extra_headers={"X-Aegis-Provider": "ollama"},
)
```

The optional `X-Aegis-Provider` request header pins the request to a registered provider.

These response headers describe how a request was served:

| Header | Value |
| --- | --- |
| `X-Request-ID` | The ID of the request, on every response; see [Request IDs and logs](#request-ids-and-logs) |
| `X-Aegis-Provider` | The provider that served the completion |
| `X-Aegis-Fallback-Used` | `true` if a fallback provider replaced the default one, otherwise `false` |
| `X-Aegis-Cost-USD` | What the completion cost, such as `0.000164`; not sent for streams or if it is unknown, see [Cost](#cost) |
| `X-Aegis-Complexity` | How demanding the request is: `simple`, `medium`, or `complex`; see [Complexity](#complexity) |

`model` accepts a provider's own model name, `auto` for the provider's default, or the tiers `fast`
and `flagship`. A model of another vendor is translated to the closest equivalent, so the same request
works with every provider. The `model` field of the response names the model that answered.

| Tier | `openai` | `gemini` | `ollama` |
| --- | --- | --- | --- |
| `fast` | `gpt-6-luna` | `gemini-3.6-flash` | The configured default |
| `flagship` | `gpt-6.2-sol` | `gemini-4-carbon` | The configured default |

- **Retired models:** OpenAI shuts down `gpt-4o`, `gpt-4o-mini`, `gpt-4.1`, and `gpt-4.1-mini` on
  2027-01-14. Requests for them, or for their dated snapshots, are served by the current model of the same
  tier. A default model from the configuration is used as it is.
- **Length limit:** `max_completion_tokens` and the older `max_tokens` work with every provider. If both
  are sent, `max_completion_tokens` counts. For models that reason, the limit includes the tokens that
  they spend on reasoning.
- **Reasoning:** `reasoning_effort` is passed on to OpenAI and ignored by other providers. `gpt-6-luna` can
  only call tools without reasoning, so requests with tools use `none` unless they set an effort.
- **Token counts:** `usage` is left out if the provider does not report it.
  `usage.prompt_tokens_details.cached_tokens` is the part of the prompt that the provider had cached.

### Streaming

With `"stream": true`, the reply arrives as server-sent events in the OpenAI format, whichever provider
serves it:

```python
stream = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Hello"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="")
```

`"stream_options": {"include_usage": true}` adds a last chunk with the token counts and no choices.

- **Until the first chunk,** retries, fallback, circuits, and the request deadline work as for any other
  request. Errors have their normal HTTP status, and the response headers name the provider.
- **After the first chunk,** the provider can no longer be replaced. A stream may take longer than the
  request deadline, as long as no pause exceeds `STREAM_CHUNK_TIMEOUT_SECONDS`.
- **If the reply breaks off,** the last event is an [error object](#errors), and `data: [DONE]` is not
  sent. OpenAI SDKs raise an error in this case.
- **If the client disconnects,** the call to the provider is cancelled.

### Cost

The cost of a completion is calculated from the token counts that the provider reports and the prices of
the model that answered. It is sent in the `X-Aegis-Cost-USD` header and logged as `cost_usd`. The cost of
a stream is only known at its end, so it is only logged.

- **Cached tokens** have a lower price of their own.
- **Long prompts** cost more with some models: above 272,000 tokens for GPT-6, for example, the whole
  request costs twice as much for input and 1.5 times as much for output.
- **Local models** (`ollama`) and `mock` cost nothing.
- **Unknown costs** are never reported as zero. If the model has no price or the provider does not report
  the tokens, the header is missing and the log has `"cost_known": false`. This also applies to streams
  that end early.
- **Not included** are failed attempts and the surcharge of some providers for writing to their cache.

`GET /v1/pricing` lists all prices in USD per one million tokens. They are the public list prices of
2027-01-01. `PRICING_OVERRIDES_JSON` changes them or adds models:

```
PRICING_OVERRIDES_JSON={"gpt-6-luna": {"input_per_1m": 0.08, "output_per_1m": 0.40}, "my-model": {"input_per_1m": 1, "output_per_1m": 2}}
```

An override replaces the whole entry of its model. `input_per_1m` and `output_per_1m` are required; the
other fields are `cached_input_per_1m` (the input price if it is not set), `long_context_threshold`,
`long_context_input_multiplier`, `long_context_output_multiplier`, and `provider`. Without a `provider`,
models that are not in the list belong to `gemini` if their name starts with `gemini-`, and to `openai`
otherwise. The name `*` stands for all models of a provider that have no entry. Invalid prices stop the
gateway from starting.

### Complexity

A classifier with fixed rules rates how demanding a request is, from 0 to 1, and sorts it into `simple`,
`medium`, or `complex`. It understands English and Arabic, including Egyptian dialect, and runs inside the
gateway without calling a model.

The result is only an observation: **it does not change which provider or model serves the request.** It is
sent in the `X-Aegis-Complexity` header of completions and streams, and logged with the signals that led to
it, also for requests that fail. `COMPLEXITY_CLASSIFIER_ENABLED=false` turns it off. These signals count:

- **Size:** the estimated input tokens, the length of the system prompt, and the number of messages
- **Request fields:** tools, tool calls, JSON output, `reasoning_effort`, and a high limit for the reply
- **Structure of the user's text:** code, stack traces, formulas, and lists of tasks or questions
- **Intent of the latest user message:** for example, designing a system, comparing options, debugging, or
  summarizing. Greetings, short facts, and translations lower the score

The words of a system prompt never count, only its length, because applications send the same one with every
request. In texts over 12,000 characters, only the first 8,000 and the last 4,000 are searched.

Input tokens are estimated from the characters: about 4 per token for English, 1.8 for Arabic and other
scripts, and 2 for punctuation, as in code.

### Retries and fallback

- Network errors, HTTP 429, and HTTP 5xx are retried on the same provider with exponential backoff. If
  the provider sends `Retry-After`, that delay is used instead.
- After a timeout, the request moves to the next provider right away. The same provider is retried only
  if the request is pinned to it or no other provider is left.
- When the default provider keeps failing, the providers in `FALLBACK_PROVIDERS` are tried in order.
  Providers that are not enabled are skipped, and `mock` is never used as a fallback.
- A request pinned with `X-Aegis-Provider` is retried but never sent to another provider.
- Other errors, such as a rejected API key or an invalid request, are returned immediately.
- If all `HTTP_MAX_CONNECTIONS` are in use, the request fails with 503 after `HTTP_POOL_TIMEOUT_SECONDS`.
  No provider is at fault, so there is no retry or fallback and no circuit is affected. Each stream
  occupies a connection until it ends.
- `REQUEST_TOTAL_DEADLINE_SECONDS` limits the whole request. After a provider hangs for
  `PROVIDER_TIMEOUT_SECONDS`, the fallbacks share the time that is left; lower that timeout to give
  them more.

Fallback sends the prompt to every provider in the chain that it reaches. If the default provider is
local (`ollama`), cloud providers are left out of the chain, so an outage does not send prompts to a
vendor. Set `ALLOW_CLOUD_FALLBACK_FROM_LOCAL=true` to include them. Requests pinned with
`X-Aegis-Provider` are not affected.

`ollama` only counts as local if the host in `OLLAMA_BASE_URL` is one of these:

- A loopback, private (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `fc00::/7`), or link-local address
- `localhost`, or a name that ends in `.localhost`, `.local`, or `.internal`
- A name without dots, such as the Docker or Kubernetes service `ollama`

Any other host is treated like a cloud provider: **its prompts can fall back to other vendors**, and the
gateway logs `ollama_non_local_host` when it starts. Names are not looked up, so this includes a server of
your own with a public name such as `ollama.example.com`. Use its private address or an internal name, or
set `FALLBACK_PROVIDERS=none`.

### Circuit breaker

Each provider has a circuit that decides whether it is called at all:

- **Closed:** requests are sent normally. After `CIRCUIT_BREAKER_FAILURE_THRESHOLD` failed requests in
  a row, the circuit opens. It opens right away if the provider sends a `Retry-After` longer than
  `CIRCUIT_BREAKER_RECOVERY_TIMEOUT_SECONDS`.
- **Open:** the provider is not called, and requests go straight to the next provider. This lasts for
  the recovery timeout, or for `Retry-After` if that is longer, up to
  `CIRCUIT_BREAKER_MAX_COOLDOWN_SECONDS`.
- **Half-open:** after the pause, up to `CIRCUIT_BREAKER_HALF_OPEN_MAX_CALLS` requests at a time test
  the provider. `CIRCUIT_BREAKER_SUCCESS_THRESHOLD` successes in a row close the circuit, and a failure
  opens it again.

A stream counts as a success when it is complete, and as a failure when it breaks off. If the client
disconnects first, it does not count. A stream that tests a half-open circuit decides it at its end, so
other requests keep using the fallbacks until then.

A request counts as one failure after its last attempt on the provider. Rejected requests (HTTP 4xx
other than 429) do not count, and neither do calls that `REQUEST_TOTAL_DEADLINE_SECONDS` cut off before
the provider had `PROVIDER_TIMEOUT_SECONDS` to answer. Keep the timeout below the deadline, otherwise a
hanging provider never opens its circuit.

Circuits are kept in memory, so every server process has its own.

### Provider health

`GET /v1/providers/health` reports the circuit of each provider without calling any of them:

```json
{
  "status": "degraded",
  "default_provider": "openai",
  "providers": [
    {
      "name": "openai",
      "is_local": false,
      "is_default": true,
      "healthy": false,
      "circuit_state": "open",
      "failure_count": 5,
      "cooldown_remaining_seconds": 21.4,
      "last_failure_at": "2026-12-28T10:15:30.123456Z",
      "total_successes": 40,
      "total_failures": 5,
      "total_short_circuits": 3
    }
  ]
}
```

`status` is `healthy` if every circuit is closed, `unhealthy` if every circuit is open, and `degraded`
in between. `mock` is listed but only affects the status when no other provider is enabled.

With `?probe=true`, every provider is also called once, and `probe_ok` and `probe_latency_ms` are added
to its entry. Probes take at most 5 seconds and never change a circuit.

### Errors

Every failed request is answered in the OpenAI format:

```json
{
  "error": {
    "message": "messages.0.content: Input should be a valid string",
    "type": "invalid_request_error",
    "param": "messages.0.content",
    "code": "validation_error",
    "request_id": "req_1f0c9a7be5d84c62a3b7e019"
  }
}
```

| Status | `type` | `code` | Meaning |
| --- | --- | --- | --- |
| 422 | `invalid_request_error` | `validation_error` | The request is invalid; `param` names the first field that is wrong |
| 404 | `not_found_error` | `provider_not_found` | The selected provider is not registered |
| 404 | `not_found_error` | `not_found` | There is no such endpoint |
| 405 | `invalid_request_error` | `method_not_allowed` | The endpoint does not support this method |
| 502 | `api_error` | `provider_unavailable` | The provider failed, could not be reached, or limits the rate |
| 502 | `api_error` | `provider_error` | The provider rejected the request or sent an invalid reply |
| 503 | `service_unavailable_error` | `circuit_breaker_open` | All usable circuits are open |
| 503 | `service_unavailable_error` | `gateway_overloaded` | The gateway has no free connection |
| 504 | `timeout_error` | `provider_timeout` | The provider timed out or the request deadline passed |
| 500 | `server_error` | `internal_server_error` | Unexpected error in the gateway |

A 503 always has a `Retry-After` header, and a 502 has one if the provider sent it. A stream that has
already started sends the same error object as its last event. Error messages never contain prompts,
API keys, or the text of a provider's error.

### Request IDs and logs

Clients can send an `X-Request-ID` of up to 64 letters, digits, dots, underscores, and hyphens. If it is
missing or has any other form, the gateway creates one. The ID is returned in the `X-Request-ID` header
and in error objects, and it is part of every log entry about the request.

Logs go to stdout as one JSON object per line (`LOG_FORMAT=json`):

```json
{"timestamp": "2026-12-31T10:15:30.123Z", "level": "INFO", "logger": "aegis_ai.api.middleware", "event": "http_request_completed", "request_id": "req_1f0c9a7be5d84c62a3b7e019", "method": "POST", "path": "/v1/chat/completions", "status_code": 200, "duration_ms": 1840.52, "model": "gemini-3.6-flash", "stream": true, "complexity": "medium", "complexity_score": 0.35, "complexity_language": "en", "complexity_signals": ["moderate_intent_en"], "estimated_input_tokens": 21, "provider": "gemini", "fallback_used": true, "attempts": 4, "ttft_ms": 612.3, "stream_outcome": "completed", "prompt_tokens": 9, "completion_tokens": 120, "total_tokens": 129, "cached_tokens": 0, "cost_known": true, "cost_usd": 0.0009135}
```

| Event | Level | Meaning and fields |
| --- | --- | --- |
| `http_request_completed` | `INFO` | The response has ended. Streams are logged at their end, not when they start |
| `provider_retry` | `WARNING` | `attempt` of `max_attempts` has failed for a `reason` (`timeout`, `unavailable`, or `rate_limited`); the next one follows after `delay_seconds` |
| `provider_fallback` | `WARNING` | The request moves on `from_provider` `to_provider`; the `reason` can also be `circuit_open` |
| `circuit_state_change` | `WARNING` when opening, else `INFO` | A circuit goes `from_state` `to_state`, with its `failure_count` and `cooldown_seconds` |
| `http_pool_exhausted` | `WARNING` | No connection was free for a call to `provider` |
| `ollama_non_local_host` | `WARNING` | `OLLAMA_BASE_URL` does not point to a local `host`, so `ollama` is [treated like a cloud provider](#retries-and-fallback). Logged on startup |
| `unhandled_exception` | `ERROR` | A bug in the gateway, with the type and origin of the `exception` |

- `provider` is the last one that was called, and `attempts` counts the calls to all providers.
- `ttft_ms` is the time to the first part of a stream. `stream_outcome` is `completed`, `error`, or
  `client_disconnected`.
- Token counts and `cost_usd` are also logged for streams whose client has not asked for the usage. They
  are missing if the provider does not report the tokens, or if the stream ends early. `cost_known` tells
  whether there is a [cost](#cost).
- `complexity` and the other fields of the [classifier](#complexity) describe the request.
  `complexity_signals` are fixed names of rules, never words from the prompt. `estimated_input_tokens` is
  known before the provider is called; `prompt_tokens` is what the provider has counted.
- Failed requests have the `error_code` and `error_message` that the client received.

Prompts, replies, query strings, and the text of provider errors are not logged. Exceptions appear
without their message, because it could quote a prompt. As a second line of defense, fields such as
`authorization` or `messages` are dropped from every entry, and anything that looks like an API key is
masked. `http_request_completed` replaces the access log of uvicorn.

## Tests

```bash
ruff check .
pytest -v
```

The suite runs offline and needs no provider API keys.
