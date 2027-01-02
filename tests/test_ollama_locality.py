import json
import logging
from typing import Any

import pytest
from conftest import UNAVAILABLE, GatewayFactory, LogReader, Upstreams

from aegis_ai.core.network import is_local_base_url, split_http_url
from aegis_ai.providers import MockLLMProvider, OllamaProvider, ProviderUnavailableError

CHAT_URL = "/v1/chat/completions"
WARNING = "ollama_non_local_host"
REMOTE_URL = "https://ollama.test"


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:11434",
        "http://LocalHost:11434/",
        "http://localhost.:11434",
        "http://ollama.localhost:11434",
        "http://127.0.0.1:11434",
        "http://127.8.9.10:11434",
        "http://[::1]:11434",
        "http://10.0.0.5:11434",
        "http://10.255.255.255",
        "http://172.16.0.10:11434",
        "http://172.31.255.255",
        "http://192.168.1.50:11434",
        "http://169.254.10.20",
        "http://[fd12:3456::1]:11434",
        "http://[fe80::1]:11434",
        "http://[::ffff:10.0.0.5]:11434",
        "http://[::ffff:127.0.0.1]:11434",
        "http://ollama:11434",
        "http://ollama-gpu:11434",
        "https://ollama_gpu_1",
        "http://gpu-box.internal:11434",
        "http://host.docker.internal:11434",
        "http://ollama.models.svc.cluster.local",
        "http://mac.local:11434",
        "http://user:secret@ollama:11434",
    ],
)
def test_local_urls(url: str) -> None:
    assert is_local_base_url(url) is True


@pytest.mark.parametrize(
    "url",
    [
        "https://ollama.example.com",
        "https://api.remote-llm.io/v1",
        "http://ollama.example.com.",
        "http://8.8.8.8:11434",
        "http://1.1.1.1:11434",
        "http://172.15.255.255",
        "http://172.32.0.1",
        "http://192.169.0.1",
        "http://[2001:4860:4860::8888]:11434",
        "http://[::ffff:8.8.8.8]:11434",
        # Reserved for other purposes than private networks.
        "http://0.0.0.0:11434",
        "http://[::]:11434",
        "http://224.0.0.1",
        "http://[ff02::1]",
        "http://192.0.2.1",
        "http://240.0.0.1",
        "http://100.64.0.1",
        # Other ways to write 8.8.8.8.
        "http://134744072:11434",
        "http://0x08080808:11434",
        # Local names in the wrong place.
        "http://localhost.example.com",
        "http://gpu.local.example.com",
        "http://notlocalhost.com",
        "http://localhost@ollama.example.com",
        # A dot that only becomes one when the name is encoded.
        "http://example\u3002com",
        "",
        "localhost",
        "localhost:11434",
        "//localhost:11434",
        "http://",
        "http://:11434",
        "http://[::1",
        "ftp://localhost:11434",
        "file://localhost/models",
    ],
)
def test_remote_and_invalid_urls(url: str) -> None:
    assert is_local_base_url(url) is False


def test_names_are_not_resolved(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: Any, **__: Any) -> None:
        raise AssertionError("no lookups allowed")

    for function in ("getaddrinfo", "gethostbyname", "create_connection"):
        monkeypatch.setattr(f"socket.{function}", fail)

    assert is_local_base_url("http://ollama:11434") is True
    assert is_local_base_url("https://ollama.example.com") is False


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://user:secret@Ollama.Example.com:8443/api?key=1", ("https", "ollama.example.com")),
        ("http://[::1]:11434", ("http", "::1")),
        # Without a scheme, the user name would be taken for one.
        ("admin:secret@ollama.example.com", None),
        ("http://[::1", None),
    ],
)
def test_only_scheme_and_host_are_kept(url: str, expected: tuple[str, str] | None) -> None:
    assert split_http_url(url) == expected


@pytest.mark.parametrize(
    ("url", "scheme", "host"),
    [
        ("https://admin:hunter2@ollama.example.com:8443/hunter2", "https", "ollama.example.com"),
        ("admin:hunter2@ollama.example.com", None, None),
    ],
)
def test_remote_provider_is_reported_without_credentials(
    caplog: pytest.LogCaptureFixture, url: str, scheme: str | None, host: str | None
) -> None:
    provider = OllamaProvider(base_url=url, default_model="llama3.2")

    assert provider.is_local is False
    (record,) = caplog.records
    assert (record.message, record.levelno) == (WARNING, logging.WARNING)
    assert (record.scheme, record.host) == (scheme, host)
    fields = json.dumps(vars(record), default=str)
    assert "admin" not in fields
    assert "hunter2" not in fields


def test_local_provider_is_not_reported(caplog: pytest.LogCaptureFixture) -> None:
    provider = OllamaProvider(base_url="http://localhost:11434", default_model="llama3.2")

    assert provider.is_local is True
    assert caplog.records == []


def test_gateway_reports_a_remote_host_once_on_startup(
    start_gateway: GatewayFactory, read_logs: LogReader
) -> None:
    client = start_gateway(ollama_base_url="https://admin:hunter2@ollama.test")

    (entry,) = read_logs()
    assert (entry["level"], entry["event"]) == ("WARNING", WARNING)
    assert (entry["scheme"], entry["host"]) == ("https", "ollama.test")
    assert "hunter2" not in str(entry)

    providers = client.get("/v1/providers/health").json()["providers"]
    assert {p["name"]: p["is_local"] for p in providers}["ollama"] is False


@pytest.mark.parametrize("stream", [False, True])
def test_local_ollama_blocks_cloud_fallback(
    start_gateway: GatewayFactory, upstreams: Upstreams, stream: bool
) -> None:
    upstreams.outcomes["ollama"] = [UNAVAILABLE]
    client = start_gateway(default_provider="ollama", retry_max_attempts=1)

    response = client.post(CHAT_URL, json=request_body(stream))

    assert response.status_code == 502
    assert upstreams.calls == ["ollama"]


def test_remote_ollama_falls_back_like_any_cloud_provider(
    start_gateway: GatewayFactory, upstreams: Upstreams
) -> None:
    upstreams.outcomes["ollama"] = [UNAVAILABLE]
    client = start_gateway(
        default_provider="ollama", ollama_base_url=REMOTE_URL, retry_max_attempts=1
    )

    response = client.post(CHAT_URL, json=request_body())

    assert response.headers["X-Aegis-Provider"] == "openai"
    assert upstreams.calls == ["ollama", "openai"]


@pytest.mark.parametrize(("url", "calls"), [(REMOTE_URL, []), ("http://ollama:11434", ["ollama"])])
def test_only_a_local_ollama_takes_over_for_a_local_provider(
    start_gateway: GatewayFactory, upstreams: Upstreams, url: str, calls: list[str]
) -> None:
    client = start_gateway(default_provider="mock", ollama_base_url=url, retry_max_attempts=1)
    outage = MockLLMProvider(fail_with=ProviderUnavailableError("down"))
    client.app.state.provider_registry.register(outage)

    response = client.post(CHAT_URL, json=request_body())

    assert response.status_code == (200 if calls else 502)
    assert upstreams.calls == calls


def request_body(stream: bool = False) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": "Hello"}], "stream": stream}
