"""Common interface for chat model providers."""
from __future__ import annotations

from typing import Any, Protocol, Sequence, runtime_checkable

from ..message import Message
from ..response import ModelResponse


@runtime_checkable
class ModelProvider(Protocol):
    """Backend capable of generating text and structured tool calls."""

    def generate_response(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
        *,
        tool_choice: str = "auto",
    ) -> ModelResponse:
        """Generate the next assistant response."""
        ...

    def generate(self, messages: Sequence[Message]) -> str:
        """Generate a text-only response."""
        ...
