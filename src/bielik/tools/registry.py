"""Registry for tools available to an agent."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Callable

from .tool import Tool


class ToolRegistry:
    """Store tools by name and provide controlled lookup and invocation."""

    def __init__(
        self,
        tools: Iterable[Tool | Callable[..., Any]] | None = None,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        for item in tools or ():
            self.register(item)

    def register(
        self,
        item: Tool | Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        requires_approval: bool = False,
    ) -> Tool:
        if isinstance(item, Tool):
            if name is not None or description is not None or requires_approval:
                raise TypeError("Do not override metadata when registering a Tool")
            registered = item
        else:
            registered = Tool(
                item,
                name=name,
                description=description,
                requires_approval=requires_approval,
            )

        assert registered.name is not None
        if registered.name in self._tools:
            raise ValueError(
                f"A tool named '{registered.name}' is already registered"
            )
        self._tools[registered.name] = registered
        return registered

    def unregister(self, name: str) -> Tool:
        try:
            return self._tools.pop(name)
        except KeyError as error:
            raise KeyError(f"No tool named '{name}' is registered") from error

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as error:
            raise KeyError(f"No tool named '{name}' is registered") from error

    def invoke(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> Any:
        return self.get(name).invoke(arguments if arguments is not None else {})

    def definitions(self) -> list[dict[str, Any]]:
        return [item.definition for item in self._tools.values()]

    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)
