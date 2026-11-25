"""Chat message representation used internally by the agent."""

from dataclasses import dataclass
from typing import Literal

MessageRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Message:
    """A single message in a chat conversation."""

    role: MessageRole
    content: str

    def as_dict(self) -> dict[str, str]:
        """Convert the message to the format expected by llama.cpp."""
        return {"role": self.role, "content": self.content}
