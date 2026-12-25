from __future__ import annotations

import json
from io import BytesIO
from unittest.mock import MagicMock, Mock
from urllib.error import HTTPError, URLError

import pytest

from biomedical_time_series_agent import ollama_client
from biomedical_time_series_agent.ollama_client import (
    OllamaClient,
    OllamaClientError,
)


def patch_urlopen(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict,
) -> Mock:
    """Mock the local Ollama HTTP response."""

    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps(payload).encode(
        "utf-8"
    )

    mock_request = Mock(return_value=response)

    monkeypatch.setattr(
        ollama_client,
        "urlopen",
        mock_request,
    )

    return mock_request


def make_response(
    *,
    content: str = "Test response",
    tool_calls: list | None = None,
) -> dict:
    """Build a valid Ollama chat response."""

    message = {
        "role": "assistant",
        "content": content,
    }

    if tool_calls is not None:
        message["tool_calls"] = tool_calls

    return {
        "model": "qwen2.5:1.5b",
        "message": message,
        "done": True,
        "total_duration": 1000000,
        "prompt_eval_count": 10,
        "eval_count": 5,
    }


def test_client_accepts_localhost_urls() -> None:
    """Supported local Ollama addresses must be accepted."""

    client = OllamaClient(base_url="http://localhost:11434/")

    assert client.model == "qwen2.5:1.5b"


@pytest.mark.parametrize(
    "base_url",
    [
        "https://localhost:11434",
        "http://example.com:11434",
        "http://192.168.1.10:11434",
        "http://user:password@localhost:11434",
        "http://localhost:11434/api",
    ],
)
def test_client_rejects_non_local_urls(base_url: str) -> None:
    """Remote or unsupported endpoints must be rejected."""

    with pytest.raises(ValueError, match="local"):
        OllamaClient(base_url=base_url)


@pytest.mark.parametrize(
    "timeout",
    [
        0,
        -1,
        float("inf"),
        float("nan"),
        True,
    ],
)
def test_client_rejects_invalid_timeout(
    timeout: float,
) -> None:
    """Timeout must be a positive finite number."""

    with pytest.raises(ValueError, match="Timeout"):
        OllamaClient(timeout=timeout)


def test_client_rejects_empty_model_name() -> None:
    """Model name must not be empty."""

    with pytest.raises(ValueError, match="Model name"):
        OllamaClient(model=" ")


def test_chat_sends_valid_request_and_parses_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chat must send a local request and parse its response."""

    mocked_request = patch_urlopen(
        monkeypatch,
        make_response(content="Hello from Ollama."),
    )

    client = OllamaClient()

    result = client.chat([{"role": "user", "content": "Hello"}])

    assert result.model == "qwen2.5:1.5b"
    assert result.content == "Hello from Ollama."
    assert result.tool_calls == ()
    assert result.done is True
    assert result.total_duration == 1000000
    assert result.prompt_eval_count == 10
    assert result.eval_count == 5

    request = mocked_request.call_args.args[0]
    request_payload = json.loads(request.data)

    assert request.full_url == ("http://127.0.0.1:11434/api/chat")
    assert request.get_method() == "POST"
    assert request_payload["model"] == "qwen2.5:1.5b"
    assert request_payload["stream"] is False
    assert request_payload["messages"] == [{"role": "user", "content": "Hello"}]

    assert mocked_request.call_args.kwargs["timeout"] == 120.0


def test_chat_parses_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tool calls must be parsed but not executed by the client."""

    tool_definition = {
        "type": "function",
        "function": {
            "name": "get_ecg_status",
            "description": "Get ECG processing status.",
            "parameters": {
                "type": "object",
                "properties": {"patient_id": {"type": "string"}},
                "required": ["patient_id"],
            },
        },
    }

    response_payload = make_response(
        content="",
        tool_calls=[
            {
                "function": {
                    "name": "get_ecg_status",
                    "arguments": {"patient_id": "TEST-001"},
                }
            }
        ],
    )

    mocked_request = patch_urlopen(
        monkeypatch,
        response_payload,
    )

    client = OllamaClient()

    result = client.chat(
        [{"role": "user", "content": "Check ECG status."}],
        tools=[tool_definition],
    )

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "get_ecg_status"
    assert result.tool_calls[0].arguments == {"patient_id": "TEST-001"}

    request_payload = json.loads(mocked_request.call_args.args[0].data)

    assert request_payload["tools"] == [tool_definition]


def test_chat_rejects_empty_messages() -> None:
    """An empty conversation must be rejected."""

    client = OllamaClient()

    with pytest.raises(ValueError, match="At least one"):
        client.chat([])


def test_chat_rejects_invalid_message_role() -> None:
    """Only supported message roles are accepted."""

    client = OllamaClient()

    with pytest.raises(ValueError, match="Unsupported message role"):
        client.chat([{"role": "unknown", "content": "Hello"}])


def test_chat_rejects_non_string_message_content() -> None:
    """Message content must be a string."""

    client = OllamaClient()

    with pytest.raises(ValueError, match="must be a string"):
        client.chat([{"role": "user", "content": 123}])


def test_chat_rejects_invalid_json_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed server JSON must raise a client error."""

    response = MagicMock()
    response.__enter__.return_value.read.return_value = b"{invalid"

    monkeypatch.setattr(
        ollama_client,
        "urlopen",
        Mock(return_value=response),
    )

    with pytest.raises(OllamaClientError, match="invalid JSON"):
        OllamaClient().chat([{"role": "user", "content": "Hello"}])


def test_chat_handles_http_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP errors must include the server error response."""

    error = HTTPError(
        url="http://127.0.0.1:11434/api/chat",
        code=500,
        msg="Server error",
        hdrs=None,
        fp=BytesIO(b"Internal server error"),
    )

    monkeypatch.setattr(
        ollama_client,
        "urlopen",
        Mock(side_effect=error),
    )

    with pytest.raises(
        OllamaClientError,
        match="HTTP error 500",
    ):
        OllamaClient().chat([{"role": "user", "content": "Hello"}])


def test_chat_handles_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unavailable local Ollama server must raise a clear error."""

    monkeypatch.setattr(
        ollama_client,
        "urlopen",
        Mock(side_effect=URLError("Connection refused")),
    )

    with pytest.raises(
        OllamaClientError,
        match="Cannot connect",
    ):
        OllamaClient().chat([{"role": "user", "content": "Hello"}])


def test_chat_rejects_invalid_tool_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed tool-call arguments must not be accepted."""

    response_payload = make_response(
        tool_calls=[
            {
                "function": {
                    "name": "get_ecg_status",
                    "arguments": ["invalid"],
                }
            }
        ],
    )

    patch_urlopen(monkeypatch, response_payload)

    with pytest.raises(
        OllamaClientError,
        match="Invalid function arguments",
    ):
        OllamaClient().chat([{"role": "user", "content": "Hello"}])


def test_chat_rejects_invalid_completion_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The response must contain a boolean done field."""

    response_payload = make_response()
    response_payload["done"] = "true"

    patch_urlopen(monkeypatch, response_payload)

    with pytest.raises(
        OllamaClientError,
        match="boolean done",
    ):
        OllamaClient().chat([{"role": "user", "content": "Hello"}])
