"""Local Ollama inference client."""

from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class OllamaClientError(RuntimeError):
    """Raised when a local Ollama request fails."""


class OllamaClient:
    """Minimal client for local Ollama text generation."""

    GENERATE_URL = "http://localhost:11434/api/generate"

    def __init__(self, timeout_seconds: float = 120.0) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero.")

        self.timeout_seconds = timeout_seconds

    def generate(
        self,
        *,
        model: str,
        prompt: str,
        system: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> str:
        """Generate text using a model available in local Ollama."""

        if not model or not model.strip():
            raise ValueError("A model identifier is required.")

        if not prompt or not prompt.strip():
            raise ValueError("A non-empty prompt is required.")

        payload: dict[str, Any] = {
            "model": model.strip(),
            "prompt": prompt,
            "stream": False,
        }

        if system is not None:
            if not system.strip():
                raise ValueError("system must not be empty when provided.")

            payload["system"] = system

        if options is not None:
            if not isinstance(options, dict):
                raise TypeError("options must be a dictionary.")

            payload["options"] = options

        request = Request(
            url=self.GENERATE_URL,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(
                request,
                timeout=self.timeout_seconds,
            ) as response:
                response_body = response.read()

        except HTTPError as exc:
            error_body = (
                exc.read()
                .decode(
                    "utf-8",
                    errors="replace",
                )
                .strip()
            )

            detail = error_body or str(exc.reason)

            raise OllamaClientError(
                f"Local Ollama returned HTTP {exc.code}: {detail}"
            ) from exc

        except URLError as exc:
            raise OllamaClientError(f"Cannot reach local Ollama: {exc.reason}") from exc

        except TimeoutError as exc:
            raise OllamaClientError("Local Ollama request timed out.") from exc

        try:
            result = json.loads(response_body.decode("utf-8"))

        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OllamaClientError(
                "Local Ollama returned an invalid JSON response."
            ) from exc

        if not isinstance(result, dict):
            raise OllamaClientError(
                "Local Ollama returned an unexpected response structure."
            )

        api_error = result.get("error")

        if api_error:
            raise OllamaClientError(f"Local Ollama generation failed: {api_error}")

        if result.get("done") is False:
            raise OllamaClientError("Local Ollama returned an incomplete generation.")

        generated_text = result.get("response")

        if not isinstance(generated_text, str) or not generated_text.strip():
            done_reason = result.get("done_reason", "unknown")

            raise OllamaClientError(
                f"Local Ollama returned an empty generation. Done reason: {done_reason}"
            )

        return generated_text.strip()
