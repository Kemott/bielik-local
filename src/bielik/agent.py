"""Conversational and tool-using interface for a local Bielik model."""
import json
from pathlib import Path
from typing import Callable, Literal

from .config import DEFAULT_CONTEXT_SIZE
from .message import Message
from .model import BielikModel
from .response import ModelResponse
from .tools import ToolExecutor


class ToolLoopLimitError(RuntimeError):
    """The agent reached a configured tool-use loop limit."""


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

    def ask_with_tools(
        self,
        prompt: str,
        executor: ToolExecutor,
        *,
        max_iterations: int = 5,
        max_tool_calls: int = 10,
        approval_callback: Callable[[str, dict], bool] | None = None,
    ) -> str:
        """Ask the model and execute its registered tool calls within strict limits.

        Tools marked as requiring approval are denied unless an approval callback
        is supplied and explicitly returns True. Tool failures are returned to the
        model as structured error results so it can recover or explain the issue.
        """
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        if not isinstance(max_iterations, int) or isinstance(max_iterations, bool) or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        if not isinstance(max_tool_calls, int) or isinstance(max_tool_calls, bool) or max_tool_calls < 1:
            raise ValueError("max_tool_calls must be a positive integer")

        messages = [*self._history, Message(role="user", content=prompt)]
        definitions = executor.definitions()
        executed_calls = 0

        for _ in range(max_iterations):
            response: ModelResponse = self._model.generate_response(messages, definitions)
            messages.append(Message(
                role="assistant",
                content=response.content,
                tool_calls=[call.as_dict() for call in response.tool_calls] if response.tool_calls else None,
            ))

            if not response.tool_calls:
                self._history = messages
                return response.content or ""

            for call in response.tool_calls:
                if executed_calls >= max_tool_calls:
                    result = {"error": "tool_call_limit_reached", "message": "The maximum number of tool calls has been reached."}
                else:
                    try:
                        if executor.requires_approval(call.name) and (
                            approval_callback is None or not approval_callback(call.name, call.arguments)
                        ):
                            result = {"error": "approval_required", "message": "Execution was not approved."}
                        else:
                            executed_calls += 1
                            value = executor.execute(call.name, call.arguments)
                            result = {"ok": True, "result": value}
                            # Ensure tool output can be represented in the model conversation.
                            json.dumps(result, ensure_ascii=False, allow_nan=False)
                    except Exception as error:
                        result = {"error": type(error).__name__, "message": str(error)}

                try:
                    tool_content = json.dumps(result, ensure_ascii=False, allow_nan=False)
                except (TypeError, ValueError):
                    tool_content = json.dumps({
                        "error": "invalid_tool_output",
                        "message": "The tool returned a value that is not JSON serializable.",
                    })
                messages.append(Message(
                    role="tool",
                    content=tool_content,
                    name=call.name,
                    tool_call_id=call.id,
                ))

        self._history = messages
        raise ToolLoopLimitError(
            f"Agent reached the maximum of {max_iterations} model iterations"
        )

    def clear(self) -> None:
        """Clear conversation history while preserving the system prompt."""
        self._history = []
        if self._system_prompt:
            self._history.append(
                Message(role="system", content=self._system_prompt)
            )
