from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

DEFAULT_MODEL = "qwen2.5:1.5b"
DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT = 120.0

ALLOWED_ROLES = {"system", "user", "assistant", "tool"}
ALLOWED_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class OllamaClientError(RuntimeError):
    """Raised when local Ollama communication fails."""


@dataclass(frozen=True, slots=True)
class OllamaToolCall:
    """A function call requested by the Ollama assistant."""

    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class OllamaChatResult:
    """Structured response returned by the Ollama chat endpoint."""

    model: str
    content: str
    tool_calls: tuple[OllamaToolCall, ...]
    done: bool
    total_duration: int | None
    prompt_eval_count: int | None
    eval_count: int | None


class OllamaClient:
    """HTTP client restricted to a local Ollama server."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Model name must be a non-empty string.")

        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Timeout must be a positive finite number.")

        self._base_url = self._validate_local_url(base_url)
        self.model = model.strip()
        self.timeout = float(timeout)

    @staticmethod
    def _validate_local_url(base_url: str) -> str:
        """Reject non-local and unsupported Ollama endpoints."""

        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("Ollama base URL must be a non-empty string.")

        try:
            parsed = urlsplit(base_url.strip())

            if (
                parsed.scheme != "http"
                or parsed.hostname not in ALLOWED_LOCAL_HOSTS
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path not in ("", "/")
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("Only a local HTTP Ollama endpoint is allowed.")

            # Accessing port also validates malformed port values.
            port = parsed.port

            if port is not None and not 1 <= port <= 65535:
                raise ValueError("Ollama port is outside the valid range.")

        except ValueError as exc:
            raise ValueError(f"Invalid local Ollama URL: {exc}") from exc

        return f"http://{parsed.netloc}"

    @staticmethod
    def _validate_messages(
        messages: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Validate and normalize chat messages."""

        if isinstance(messages, (str, bytes)) or not messages:
            raise ValueError("At least one chat message is required.")

        normalized: list[dict[str, Any]] = []

        for index, message in enumerate(messages):
            if not isinstance(message, Mapping):
                raise ValueError(f"Message at index {index} must be a mapping.")

            role = message.get("role")
            content = message.get("content")

            if role not in ALLOWED_ROLES:
                raise ValueError(f"Unsupported message role at index {index}: {role!r}")

            if not isinstance(content, str):
                raise ValueError(f"Message content at index {index} must be a string.")

            normalized.append(dict(message))

        return normalized

    @staticmethod
    def _parse_optional_int(
        response: Mapping[str, Any],
        key: str,
    ) -> int | None:
        value = response.get(key)

        if value is None:
            return None

        if isinstance(value, bool) or not isinstance(value, int):
            raise OllamaClientError(f"Invalid integer response field: {key}")

        if value < 0:
            raise OllamaClientError(f"Negative response field: {key}")

        return value

    @staticmethod
    def _parse_tool_calls(
        raw_tool_calls: Any,
    ) -> tuple[OllamaToolCall, ...]:
        """Validate tool calls returned by Ollama."""

        if raw_tool_calls is None:
            return ()

        if not isinstance(raw_tool_calls, list):
            raise OllamaClientError("Ollama tool_calls must be a list.")

        parsed_calls: list[OllamaToolCall] = []

        for index, tool_call in enumerate(raw_tool_calls):
            if not isinstance(tool_call, Mapping):
                raise OllamaClientError(f"Invalid tool call at index {index}.")

            function = tool_call.get("function")

            if not isinstance(function, Mapping):
                raise OllamaClientError(f"Missing function data in tool call {index}.")

            name = function.get("name")
            arguments = function.get("arguments", {})

            if not isinstance(name, str) or not name.strip():
                raise OllamaClientError(f"Invalid function name in tool call {index}.")

            if not isinstance(arguments, Mapping):
                raise OllamaClientError(
                    f"Invalid function arguments in tool call {index}."
                )

            parsed_calls.append(
                OllamaToolCall(
                    name=name.strip(),
                    arguments=dict(arguments),
                )
            )

        return tuple(parsed_calls)

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> OllamaChatResult:
        """
        Send a non-streaming chat request to local Ollama.

        Tool definitions are passed to Ollama. Their execution is
        intentionally handled by the agent orchestration layer.
        """

        normalized_messages = self._validate_messages(messages)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": normalized_messages,
            "stream": False,
        }

        if tools is not None:
            if isinstance(tools, (str, bytes)):
                raise ValueError("Tools must be a sequence of mappings.")

            normalized_tools = []

            for index, tool in enumerate(tools):
                if not isinstance(tool, Mapping):
                    raise ValueError(
                        f"Tool definition at index {index} must be a mapping."
                    )

                normalized_tools.append(dict(tool))

            payload["tools"] = normalized_tools

        if options is not None:
            if not isinstance(options, Mapping):
                raise ValueError("Ollama options must be a mapping.")

            payload["options"] = dict(options)

        request_body = json.dumps(payload).encode("utf-8")

        request = Request(
            url=f"{self._base_url}/api/chat",
            data=request_body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw_response = response.read()

        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")

            raise OllamaClientError(
                f"Ollama HTTP error {exc.code}: {error_body}"
            ) from exc

        except URLError as exc:
            raise OllamaClientError(
                f"Cannot connect to local Ollama: {exc.reason}"
            ) from exc

        except TimeoutError as exc:
            raise OllamaClientError(
                f"Ollama request timed out after {self.timeout} seconds."
            ) from exc

        except OSError as exc:
            raise OllamaClientError(f"Ollama communication failed: {exc}") from exc

        try:
            response_data = json.loads(raw_response)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise OllamaClientError("Ollama returned invalid JSON.") from exc

        if not isinstance(response_data, dict):
            raise OllamaClientError("Ollama response must be a JSON object.")

        server_error = response_data.get("error")

        if server_error:
            raise OllamaClientError(f"Ollama returned an error: {server_error}")

        message = response_data.get("message")

        if not isinstance(message, Mapping):
            raise OllamaClientError("Ollama response does not contain a valid message.")

        role = message.get("role")
        content = message.get("content", "")

        if role != "assistant":
            raise OllamaClientError(f"Expected assistant response, received: {role!r}")

        if not isinstance(content, str):
            raise OllamaClientError("Assistant response content must be a string.")

        tool_calls = self._parse_tool_calls(message.get("tool_calls"))

        response_model = response_data.get("model", self.model)

        if not isinstance(response_model, str):
            raise OllamaClientError("Invalid model name in Ollama response.")

        done = response_data.get("done")

        if not isinstance(done, bool):
            raise OllamaClientError(
                "Ollama response must contain a boolean done field."
            )

        return OllamaChatResult(
            model=response_model,
            content=content,
            tool_calls=tool_calls,
            done=done,
            total_duration=self._parse_optional_int(
                response_data,
                "total_duration",
            ),
            prompt_eval_count=self._parse_optional_int(
                response_data,
                "prompt_eval_count",
            ),
            eval_count=self._parse_optional_int(
                response_data,
                "eval_count",
            ),
        )


__all__ = [
    "OllamaChatResult",
    "OllamaClient",
    "OllamaClientError",
    "OllamaToolCall",
]
