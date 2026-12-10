"""OpenAI-compatible HTTP providers for hosted APIs and remote inference servers."""
from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ..exceptions import BielikError
from ..message import Message
from ..response import ModelResponse


class ProviderError(BielikError, RuntimeError):
    """A remote model provider could not complete a request."""


class ProviderTimeoutError(ProviderError):
    """A remote model request exceeded its configured timeout."""


class APIModelProvider:
    """Call an OpenAI-compatible chat-completions endpoint.

    This works with hosted APIs and self-hosted inference servers that implement
    the OpenAI chat-completions schema. Keep API keys outside source code, for
    example in environment variables loaded by the application.
    """

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        headers: Mapping[str, str] | None = None,
        max_response_bytes: int = 10_000_000,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if not isinstance(base_url, str) or not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must be an HTTP(S) URL")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a finite number greater than zero")
        self.model = model
        normalized = base_url.rstrip("/")
        self.endpoint = normalized if normalized.endswith("/chat/completions") else normalized + "/chat/completions"
        if (
            not isinstance(max_response_bytes, int)
            or isinstance(max_response_bytes, bool)
            or max_response_bytes <= 0
        ):
            raise ValueError("max_response_bytes must be a positive integer")
        self.api_key = api_key
        self.timeout = float(timeout)
        self.headers = dict(headers or {})
        self.max_response_bytes = max_response_bytes

    def generate_response(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
        *,
        tool_choice: str = "auto",
    ) -> ModelResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [message.as_dict() for message in messages],
        }
        if tools:
            payload["tools"] = [
                {"type": "function", "function": definition}
                for definition in tools
            ]
            payload["tool_choice"] = tool_choice

        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        headers.update(self.headers)
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read(self.max_response_bytes + 1)
            if len(raw) > self.max_response_bytes:
                raise ProviderError(
                    f"Model endpoint response exceeded the {self.max_response_bytes}-byte limit"
                )
        except HTTPError as error:
            detail = error.read(2000).decode("utf-8", errors="replace")
            raise ProviderError(
                f"Model endpoint returned HTTP {error.code}: {detail}"
            ) from error
        except URLError as error:
            reason = getattr(error, "reason", error)
            if isinstance(reason, TimeoutError):
                raise ProviderTimeoutError("Model request timed out") from error
            raise ProviderError(f"Could not reach model endpoint: {reason}") from error
        except TimeoutError as error:
            raise ProviderTimeoutError("Model request timed out") from error
        except OSError as error:
            raise ProviderError(f"Model request failed: {error}") from error

        try:
            result = json.loads(raw.decode("utf-8"))
            return ModelResponse.from_chat_completion(result)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
            raise ProviderError(f"Model endpoint returned an invalid response: {error}") from error

    def generate(self, messages: Sequence[Message]) -> str:
        response = self.generate_response(messages)
        if response.content is None:
            raise ProviderError("Model returned tool calls when a text response was expected")
        return response.content


class RemoteGPUProvider(APIModelProvider):
    """Provider for a remote GPU inference server with an OpenAI-compatible API.

    It intentionally shares the same wire protocol as APIModelProvider; the
    remote server owns model loading and GPU scheduling.
    """
