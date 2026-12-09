"""Local Bielik provider backed by llama-cpp-python."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Sequence

from ..config import DEFAULT_CONTEXT_SIZE
from ..message import Message
from ..model import BielikModel
from ..response import ModelResponse


class BielikLocalProvider:
    """Load and run a local GGUF model using llama.cpp."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        gpu: bool | Literal["auto"] = "auto",
        context_size: int = DEFAULT_CONTEXT_SIZE,
    ) -> None:
        self.model = BielikModel(
            model_path=model_path,
            gpu=gpu,
            context_size=context_size,
        )

    def generate_response(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
        *,
        tool_choice: str = "auto",
    ) -> ModelResponse:
        return self.model.generate_response(messages, tools, tool_choice=tool_choice)

    def generate(self, messages: Sequence[Message]) -> str:
        return self.model.generate(messages)

    def close(self) -> None:
        """Release the underlying local model resources."""
        self.model.close()
