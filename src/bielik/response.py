"""Structured model responses and function tool calls."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    """A function invocation requested by the model."""
    id: str
    name: str
    arguments: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }


@dataclass(frozen=True)
class ModelResponse:
    """Text and/or tool calls returned by a chat model."""
    content: str | None
    tool_calls: tuple[ToolCall, ...] = ()

    @classmethod
    def from_chat_completion(cls, result: dict[str, Any]) -> "ModelResponse":
        try:
            message = result["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError("Invalid chat completion response structure") from error

        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError("Assistant message content must be a string or null")

        raw_calls = message.get("tool_calls") or []
        if not isinstance(raw_calls, list):
            raise ValueError("Assistant tool_calls must be a list")
        calls = []
        for item in raw_calls:
            try:
                call_id = item["id"]
                function = item["function"]
                name = function["name"]
                raw_arguments = function.get("arguments", "{}")
            except (KeyError, TypeError) as error:
                raise ValueError("Malformed tool call in model response") from error
            if not isinstance(call_id, str) or not call_id:
                raise ValueError("Tool call id must be a non-empty string")
            if not isinstance(name, str) or not name:
                raise ValueError("Tool call name must be a non-empty string")
            if isinstance(raw_arguments, str):
                try:
                    arguments = json.loads(raw_arguments)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Tool call '{name}' returned invalid JSON arguments") from error
            else:
                arguments = raw_arguments
            if not isinstance(arguments, dict):
                raise ValueError(f"Tool call '{name}' arguments must be a JSON object")
            calls.append(ToolCall(call_id, name, arguments))

        if content is None and not calls:
            raise ValueError("Model response contains neither text nor tool calls")
        return cls(content=content, tool_calls=tuple(calls))
