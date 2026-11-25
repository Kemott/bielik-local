"""Simple conversational interface for a local Bielik model."""

from pathlib import Path
from typing import Literal

from .config import DEFAULT_CONTEXT_SIZE
from .message import Message
from .model import BielikModel


class Agent:
    """Run a local Bielik model and retain conversation history."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        system_prompt: str | None = None,
        gpu: bool | Literal["auto"] = "auto",
        context_size: int = DEFAULT_CONTEXT_SIZE,
    ) -> None:
        """Create an agent, downloading the default model when needed."""
        self._model = BielikModel(
            model_path=model_path,
            gpu=gpu,
            context_size=context_size,
        )
        self._system_prompt = system_prompt
        self._history: list[Message] = []
        if system_prompt:
            self._history.append(Message(role="system", content=system_prompt))

    def ask(self, prompt: str) -> str:
        """Ask the model a question and remember both sides of the exchange."""
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if not prompt.strip():
            raise ValueError("prompt must not be empty")

        messages = [*self._history, Message(role="user", content=prompt)]
        response = self._model.generate(messages)
        self._history.extend(
            [
                Message(role="user", content=prompt),
                Message(role="assistant", content=response),
            ]
        )
        return response

    def clear(self) -> None:
        """Clear conversation history while preserving the system prompt."""
        self._history = []
        if self._system_prompt:
            self._history.append(
                Message(role="system", content=self._system_prompt)
            )
