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
        if not isinstance(result, dict):
            raise ValueError("Chat completion response must be an object")
        choices = result.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("Chat completion response must contain at least one choice")
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise ValueError("Chat completion choice must contain a message object")

        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError("Assistant message content must be a string or null")

        raw_calls = message.get("tool_calls") or []
        if not isinstance(raw_calls, list):
            raise ValueError("Assistant tool_calls must be a list")
        calls = []
        seen_ids = set()
        for item in raw_calls:
            if not isinstance(item, dict):
                raise ValueError("Each tool call must be an object")
            function = item.get("function")
            if not isinstance(function, dict):
                raise ValueError("Tool call function must be an object")
            call_id = item.get("id")
            name = function.get("name")
            raw_arguments = function.get("arguments", "{}")
            if not isinstance(call_id, str) or not call_id:
                raise ValueError("Tool call id must be a non-empty string")
            if call_id in seen_ids:
                raise ValueError(f"Duplicate tool call id: {call_id}")
            seen_ids.add(call_id)
            if not isinstance(name, str) or not name:
                raise ValueError("Tool call name must be a non-empty string")
            if isinstance(raw_arguments, str):
                try:
                    arguments = json.loads(
                        raw_arguments,
                        parse_constant=lambda value: (_ for _ in ()).throw(
                            ValueError(f"Invalid JSON constant: {value}")
                        ),
                    )
                except (json.JSONDecodeError, ValueError) as error:
                    raise ValueError(
                        f"Tool call '{name}' returned invalid JSON arguments"
                    ) from error
            else:
                arguments = raw_arguments
            if not isinstance(arguments, dict):
                raise ValueError(f"Tool call '{name}' arguments must be a JSON object")
            try:
                json.dumps(arguments, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Tool call '{name}' arguments must be valid JSON data") from error
            calls.append(ToolCall(call_id, name, arguments))

        if content is None and not calls:
            raise ValueError("Model response contains neither text nor tool calls")
        return cls(content=content, tool_calls=tuple(calls))
