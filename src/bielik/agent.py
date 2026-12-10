"""Conversational and tool-using interface over pluggable model providers."""
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Callable, Literal

from .config import DEFAULT_CONTEXT_SIZE
from .exceptions import BielikError, ModelGenerationError
from .message import Message
from .providers import BielikLocalProvider, ModelProvider
from .response import ModelResponse
from .tools import ToolExecutor


class AgentStateError(BielikError, ValueError):
    """Saved agent state is invalid or cannot be read."""


class ToolLoopLimitError(BielikError, RuntimeError):
    """The agent reached a configured tool-use loop limit."""


class Agent:
    """Run a model provider and retain conversation history."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        system_prompt: str | None = None,
        gpu: bool | Literal["auto"] = "auto",
        context_size: int = DEFAULT_CONTEXT_SIZE,
        *,
        provider: ModelProvider | None = None,
    ) -> None:
        """Create an agent, downloading the default model when needed."""
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string or None")
        if provider is not None and (
            model_path is not None or gpu != "auto" or context_size != DEFAULT_CONTEXT_SIZE
        ):
            raise ValueError(
                "Pass either provider or local model configuration, not both"
            )
        selected_provider = provider if provider is not None else BielikLocalProvider(
            model_path=model_path,
            gpu=gpu,
            context_size=context_size,
        )
        if not callable(getattr(selected_provider, "generate", None)) or not callable(
            getattr(selected_provider, "generate_response", None)
        ):
            raise TypeError("provider must implement generate() and generate_response()")
        self._provider: ModelProvider = selected_provider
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
        response = self._provider.generate(messages)
        if not isinstance(response, str):
            raise ModelGenerationError("Model provider generate() must return a string")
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
        max_duration_seconds: float | None = None,
        max_tool_result_bytes: int = 1_000_000,
        checkpoint_callback: Callable[[dict], None] | None = None,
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
        if not isinstance(executor, ToolExecutor):
            raise TypeError("executor must be a ToolExecutor")
        if approval_callback is not None and not callable(approval_callback):
            raise TypeError("approval_callback must be callable or None")
        if checkpoint_callback is not None and not callable(checkpoint_callback):
            raise TypeError("checkpoint_callback must be callable or None")
        if not isinstance(max_iterations, int) or isinstance(max_iterations, bool) or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer")
        if not isinstance(max_tool_calls, int) or isinstance(max_tool_calls, bool) or max_tool_calls < 1:
            raise ValueError("max_tool_calls must be a positive integer")

        if max_duration_seconds is not None and (
            isinstance(max_duration_seconds, bool)
            or not isinstance(max_duration_seconds, (int, float))
            or not math.isfinite(max_duration_seconds)
            or max_duration_seconds <= 0
        ):
            raise ValueError("max_duration_seconds must be a positive number or None")
        if (
            not isinstance(max_tool_result_bytes, int)
            or isinstance(max_tool_result_bytes, bool)
            or max_tool_result_bytes < 64
        ):
            raise ValueError("max_tool_result_bytes must be an integer of at least 64 bytes")

        started_at = time.monotonic()
        messages = [*self._history, Message(role="user", content=prompt)]
        definitions = executor.definitions()
        executed_calls = 0
        total_result_bytes = 0

        def checkpoint() -> None:
            self._history = list(messages)
            if checkpoint_callback is not None:
                checkpoint_callback(self.export_state())

        def time_budget_exceeded() -> bool:
            return (
                max_duration_seconds is not None
                and time.monotonic() - started_at >= max_duration_seconds
            )

        checkpoint()
        for _ in range(max_iterations):
            if time_budget_exceeded():
                checkpoint()
                raise ToolLoopLimitError("Agent exceeded its execution time budget")
            response = self._provider.generate_response(messages, definitions)
            if not isinstance(response, ModelResponse):
                raise ModelGenerationError(
                    "Model provider generate_response() must return ModelResponse"
                )
            messages.append(Message(
                role="assistant",
                content=response.content,
                tool_calls=[call.as_dict() for call in response.tool_calls] if response.tool_calls else None,
            ))
            checkpoint()

            if not response.tool_calls:
                self._history = messages
                return response.content or ""

            for call in response.tool_calls:
                if time_budget_exceeded():
                    result = {"error": "execution_time_limit_reached", "message": "The agent execution time budget has been reached."}
                elif executed_calls >= max_tool_calls:
                    result = {"error": "tool_call_limit_reached", "message": "The maximum number of tool calls has been reached."}
                else:
                    try:
                        validated_arguments = executor.validate(call.name, call.arguments)
                        if executor.requires_approval(call.name) and (
                            approval_callback is None
                            or approval_callback(call.name, validated_arguments) is not True
                        ):
                            result = {"error": "approval_required", "message": "Execution was not approved."}
                        else:
                            executed_calls += 1
                            value = executor.execute(call.name, validated_arguments)
                            result = {"ok": True, "result": value}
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
                result_size = len(tool_content.encode("utf-8"))
                remaining_result_bytes = max_tool_result_bytes - total_result_bytes
                if result_size > remaining_result_bytes:
                    budget_error = json.dumps(
                        {"error": "tool_result_budget_exceeded"},
                        separators=(",", ":"),
                    )
                    tool_content = (
                        budget_error
                        if len(budget_error.encode("utf-8")) <= remaining_result_bytes
                        else ""
                    )
                    result_size = len(tool_content.encode("utf-8"))
                total_result_bytes += result_size
                messages.append(Message(
                    role="tool",
                    content=tool_content,
                    name=call.name,
                    tool_call_id=call.id,
                ))
                checkpoint()

        self._history = messages
        raise ToolLoopLimitError(
            f"Agent reached the maximum of {max_iterations} model iterations"
        )

    def export_state(self) -> dict:
        """Return a JSON-serializable snapshot of the conversation."""
        return {
            "version": 1,
            "system_prompt": self._system_prompt,
            "history": [message.as_dict() for message in self._history],
        }

    def restore_state(self, state: dict) -> None:
        """Restore a snapshot previously returned by export_state()."""
        if not isinstance(state, dict) or state.get("version") != 1:
            raise AgentStateError("Unsupported or invalid agent state version")
        system_prompt = state.get("system_prompt")
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise AgentStateError("system_prompt must be a string or null")
        raw_history = state.get("history")
        if not isinstance(raw_history, list):
            raise AgentStateError("history must be a list")

        restored = []
        allowed_roles = {"system", "user", "assistant", "tool"}
        for index, item in enumerate(raw_history):
            if not isinstance(item, dict):
                raise AgentStateError(f"history[{index}] must be an object")
            role = item.get("role")
            message_content = item.get("content")
            if not isinstance(role, str) or role not in allowed_roles:
                raise AgentStateError(f"history[{index}] has an invalid role")
            if message_content is not None and not isinstance(message_content, str):
                raise AgentStateError(f"history[{index}].content must be a string or null")
            optional_strings = {}
            for key in ("name", "tool_call_id"):
                value = item.get(key)
                if value is not None and not isinstance(value, str):
                    raise AgentStateError(f"history[{index}].{key} must be a string or null")
                optional_strings[key] = value
            calls = item.get("tool_calls")
            if calls is not None and not isinstance(calls, list):
                raise AgentStateError(f"history[{index}].tool_calls must be a list or null")
            if calls is not None and role != "assistant":
                raise AgentStateError(f"history[{index}].tool_calls are only valid on assistant messages")
            if calls is not None:
                try:
                    json.dumps(calls, ensure_ascii=False, allow_nan=False)
                    ModelResponse.from_chat_completion({
                        "choices": [{"message": {
                            "content": message_content,
                            "tool_calls": calls,
                        }}]
                    })
                except (TypeError, ValueError) as error:
                    raise AgentStateError(f"history[{index}].tool_calls are invalid") from error
            if role in {"system", "user"} and not isinstance(message_content, str):
                raise AgentStateError(f"history[{index}].content must be a string")
            if role == "tool" and (
                not isinstance(message_content, str)
                or not optional_strings["name"]
                or not optional_strings["tool_call_id"]
            ):
                raise AgentStateError(f"history[{index}] is an incomplete tool result")
            if role != "tool" and optional_strings["tool_call_id"] is not None:
                raise AgentStateError(f"history[{index}] cannot have a tool_call_id")
            if role == "system" and (index != 0 or message_content != system_prompt):
                raise AgentStateError("Only the first message may contain the configured system prompt")
            restored.append(Message(
                role=role,
                content=message_content,
                name=optional_strings["name"],
                tool_call_id=optional_strings["tool_call_id"],
                tool_calls=calls,
            ))

        if system_prompt:
            if not restored or restored[0].role != "system" or restored[0].content != system_prompt:
                raise AgentStateError("The first history message must match system_prompt")
        elif restored and restored[0].role == "system":
            raise AgentStateError("history contains a system prompt but system_prompt is null")

        self._system_prompt = system_prompt
        self._history = restored

    def save_state(self, path: str | Path) -> None:
        """Atomically save the conversation snapshot as UTF-8 JSON."""
        destination = Path(path)
        temporary_path = None
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(self.export_state(), ensure_ascii=False, indent=2, allow_nan=False)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary.write(payload)
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary_path = Path(temporary.name)
            os.replace(temporary_path, destination)
        except OSError as error:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise AgentStateError(f"Could not save agent state to '{destination}': {error}") from error

    def load_state(self, path: str | Path) -> None:
        """Load a previously saved JSON conversation snapshot."""
        source = Path(path)
        try:
            state = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise AgentStateError(f"Could not read agent state from '{source}': {error}") from error
        self.restore_state(state)

    def clear(self) -> None:
        """Clear conversation history while preserving the system prompt."""
        self._history = []
        if self._system_prompt:
            self._history.append(
                Message(role="system", content=self._system_prompt)
            )

    def close(self) -> None:
        """Release provider resources when the provider supports cleanup."""
        close = getattr(self._provider, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> "Agent":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
