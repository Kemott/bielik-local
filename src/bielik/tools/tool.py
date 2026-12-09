"""Tool definition and decorator."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .schema import schema_from_callable, validate_arguments

_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass
class Tool:
    """A callable exposed to an agent with validated arguments."""

    function: Callable[..., Any]
    name: str | None = None
    description: str | None = None
    requires_approval: bool = False
    parameters: dict[str, Any] = field(init=False)

    def __post_init__(self) -> None:
        if not callable(self.function):
            raise TypeError("Tool function must be callable")
        if not isinstance(self.requires_approval, bool):
            raise TypeError("requires_approval must be a boolean")

        self.name = self.name or getattr(self.function, "__name__", type(self.function).__name__)
        self.description = (
            self.description
            if self.description is not None
            else (getattr(self.function, "__doc__", None) or "").strip()
        )
        if not isinstance(self.name, str) or not _TOOL_NAME.fullmatch(self.name):
            raise ValueError(
                "Tool name must contain only letters, numbers, underscores "
                "or hyphens (max 64 characters)"
            )
        if not isinstance(self.description, str):
            raise TypeError("Tool description must be a string")
        self.parameters = schema_from_callable(self.function)

    @property
    def definition(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def validate(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return validate_arguments(
            self.parameters,
            arguments,
            tool_name=self.name or "tool",
        )

    def invoke(
        self,
        arguments: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        if arguments is not None and kwargs:
            raise TypeError(
                "Pass arguments as a dictionary or keyword arguments, not both"
            )
        values = arguments if arguments is not None else kwargs
        return self.function(**self.validate(values))

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Allow a decorated tool to remain directly callable."""
        return self.function(*args, **kwargs)


def tool(
    function: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    requires_approval: bool = False,
):
    """Decorator supporting bare and configured use."""

    def decorate(target: Callable[..., Any]) -> Tool:
        return Tool(
            target,
            name=name,
            description=description,
            requires_approval=requires_approval,
        )

    return decorate(function) if function is not None else decorate
