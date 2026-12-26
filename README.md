# AegisAI

AegisAI is a gateway that sits between applications and LLM providers. Clients talk to one HTTP API;
the gateway decides which model serves the request, what happens when a provider fails, whether a
cached answer is good enough, and what is allowed in and out.

The project is in early development. The gateway serves OpenAI-compatible chat completions through a
common provider interface, currently backed by an offline mock provider. The components marked as
planned below are being built on top of it.

## Architecture

```
client ──> FastAPI ──> guardrails ──> semantic cache ──> router ──> provider adapters
                            │               │              │               │
                            └───────────────┴── observability ─────────────┘
```

| Component | Responsibility | Status |
| --- | --- | --- |
| Service core | Typed settings, health endpoint, application setup | Available |
| Chat completions API | OpenAI-compatible endpoint, provider interface and registry, offline mock provider | Available |
| Multi-provider gateway | One request/response schema over several providers, with timeouts, retries, and ordered fallback | Planned |
| Cost-aware routing | Send each request to the cheapest model that meets its quality and latency needs | Planned |
| Semantic caching | Reuse responses for equivalent prompts using embedding similarity | Planned |
| Guardrails | Redact PII and reject prompt-injection attempts before a request leaves the gateway | Planned |
| Observability | Structured logs, latency and token metrics, and per-request cost | Planned |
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
| `LOG_LEVEL` | `INFO` | Log verbosity |
| `LOG_PROMPTS` | `false` | Allow prompt and response text in logs |
| `DEFAULT_PROVIDER` | `mock` | Provider that serves chat completions |
| `DEFAULT_MODEL` | `auto` | Model used when a request does not specify one; `auto` selects the provider's default |

## Running the server

```bash
uvicorn aegis_ai.main:app --reload
```

The health check is at <http://127.0.0.1:8000/health> and the interactive API docs are at
<http://127.0.0.1:8000/docs>.

## API

| Endpoint | Description |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI-compatible chat completion |
| `GET /v1/providers` | Registered providers and the default one |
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

The `X-Aegis-Provider` response header names the provider that served the request. Provider failures
return 404 (provider not registered), 502 (provider error), or 504 (provider timeout). Requests with
`"stream": true` return 501 until streaming is implemented.

## Tests

```bash
ruff check .
pytest -v
```

The suite runs offline and needs no provider API keys.
