"""Execution backends for registered in-process tools and trusted Python scripts.

Script tools are explicitly registered by the application. They are never selected
by arbitrary path or command text supplied by a model.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..exceptions import BielikError
from .registry import ToolRegistry
from .schema import validate_arguments, validate_schema_definition


class ToolExecutionError(BielikError, RuntimeError):
    """A tool failed while being executed."""


class ToolTimeoutError(ToolExecutionError):
    """A tool exceeded its execution timeout."""


class ToolProcessError(ToolExecutionError):
    """A child process exited unsuccessfully or returned invalid output."""


@dataclass(frozen=True)
class ScriptTool:
    """A trusted Python script exposed through a JSON stdin/stdout contract."""
    name: str
    script_path: Path
    parameters: dict[str, Any]
    description: str = ""
    requires_approval: bool = True
    timeout: float | None = None
    max_input_bytes: int | None = None
    max_output_bytes: int | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self.name):
            raise ValueError("Script tool name must contain only letters, numbers, underscores or hyphens (max 64 characters)")
        if not isinstance(self.parameters, dict) or self.parameters.get("type") != "object":
            raise TypeError("Script tool parameters must be an object JSON Schema")
        properties = self.parameters.get("properties", {})
        required = self.parameters.get("required", [])
        if not isinstance(properties, dict) or not all(
            isinstance(key, str) and isinstance(value, dict)
            for key, value in properties.items()
        ):
            raise TypeError("Script tool schema properties must map strings to schema objects")
        if not isinstance(required, list) or not all(isinstance(key, str) for key in required):
            raise TypeError("Script tool schema required must be a list of strings")
        if any(key not in properties for key in required):
            raise ValueError("Every required script argument must be declared in properties")
        if self.parameters.get("additionalProperties", False) is not False:
            raise ValueError("Script tool schemas must set additionalProperties to false")
        validate_schema_definition(self.parameters)
        if not isinstance(self.description, str):
            raise TypeError("Script tool description must be a string")
        if not isinstance(self.requires_approval, bool):
            raise TypeError("requires_approval must be a boolean")
        if self.timeout is not None and (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not math.isfinite(self.timeout)
            or self.timeout <= 0
        ):
            raise ValueError("Script timeout must be a finite positive number")
        for label, limit in (
            ("max_input_bytes", self.max_input_bytes),
            ("max_output_bytes", self.max_output_bytes),
        ):
            if limit is not None and (
                not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0
            ):
                raise ValueError(f"{label} must be a positive integer")
        try:
            json.dumps(self.parameters, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise TypeError("Script tool schema must contain JSON-compatible values") from error

    @property
    def definition(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


class ToolExecutor:
    """Execute registered tools locally or as isolated child Python processes.

    The process backend is a containment boundary, not a security sandbox.
    Only scripts explicitly registered by trusted application code are eligible.
    """
    def __init__(
        self,
        registry: ToolRegistry | None = None,
        *,
        scripts_root: str | Path | None = None,
        timeout: float = 30.0,
        max_output_bytes: int = 1_000_000,
        max_input_bytes: int = 1_000_000,
    ) -> None:
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a finite number greater than zero")
        if (
            not isinstance(max_output_bytes, int)
            or isinstance(max_output_bytes, bool)
            or max_output_bytes <= 0
        ):
            raise ValueError("max_output_bytes must be a positive integer")
        self.registry = registry or ToolRegistry()
        self.scripts_root = Path(scripts_root).resolve() if scripts_root is not None else None
        self.timeout = float(timeout)
        self.max_output_bytes = max_output_bytes
        if (
            not isinstance(max_input_bytes, int)
            or isinstance(max_input_bytes, bool)
            or max_input_bytes <= 0
        ):
            raise ValueError("max_input_bytes must be a positive integer")
        self.max_input_bytes = max_input_bytes
        self._scripts: dict[str, ScriptTool] = {}

    def register_script(
        self,
        name: str,
        script_path: str | Path,
        *,
        parameters: dict[str, Any],
        description: str = "",
        requires_approval: bool = True,
        timeout: float | None = None,
        max_input_bytes: int | None = None,
        max_output_bytes: int | None = None,
    ) -> ScriptTool:
        if name in self.registry.names() or name in self._scripts:
            raise ValueError(f"A tool named '{name}' is already registered")
        if self.scripts_root is None:
            raise ValueError("scripts_root must be configured before registering script tools")
        candidate = Path(script_path)
        if not candidate.is_absolute():
            candidate = self.scripts_root / candidate
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.scripts_root):
            raise ValueError("Script path must remain inside scripts_root")
        if resolved.suffix.lower() != ".py":
            raise ValueError("Script tools must point to a .py file")
        if not resolved.is_file():
            raise FileNotFoundError(f"Script file does not exist: {resolved}")
        item = ScriptTool(
            name, resolved, parameters, description, requires_approval,
            timeout, max_input_bytes, max_output_bytes,
        )
        self._scripts[name] = item
        return item

    def _check_name_collisions(self) -> None:
        duplicates = set(self.registry.names()).intersection(self._scripts)
        if duplicates:
            names = ", ".join(sorted(duplicates))
            raise ValueError(f"Tool names are registered more than once: {names}")

    def unregister_script(self, name: str) -> ScriptTool:
        try:
            return self._scripts.pop(name)
        except KeyError as error:
            raise KeyError(f"No script tool named '{name}' is registered") from error

    def requires_approval(self, name: str) -> bool:
        """Return whether executing a registered tool requires explicit approval."""
        self._check_name_collisions()
        if name in self.registry.names():
            return self.registry.get(name).requires_approval
        if name in self._scripts:
            return self._scripts[name].requires_approval
        raise KeyError(f"No tool named '{name}' is registered")

    def definitions(self) -> list[dict[str, Any]]:
        self._check_name_collisions()
        return self.registry.definitions() + [item.definition for item in self._scripts.values()]

    def names(self) -> tuple[str, ...]:
        self._check_name_collisions()
        return self.registry.names() + tuple(self._scripts)

    def validate(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Validate arguments without executing the selected tool."""
        self._check_name_collisions()
        values = arguments if arguments is not None else {}
        if name in self.registry.names():
            return self.registry.get(name).validate(values)
        script = self._scripts.get(name)
        if script is None:
            raise KeyError(f"No tool named '{name}' is registered")
        return validate_arguments(script.parameters, values, tool_name=name)

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        self._check_name_collisions()
        values = arguments if arguments is not None else {}
        if name in self.registry.names():
            return self.registry.invoke(name, values)
        script = self._scripts.get(name)
        if script is None:
            raise KeyError(f"No tool named '{name}' is registered")
        validated = self.validate(name, values)
        try:
            payload = json.dumps(validated, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise TypeError(f"Arguments for script tool '{name}' must be JSON serializable") from error

        input_limit = script.max_input_bytes or self.max_input_bytes
        output_limit = script.max_output_bytes or self.max_output_bytes
        execution_timeout = script.timeout or self.timeout
        if len(payload.encode("utf-8")) > input_limit:
            raise ToolProcessError(
                f"Arguments for script tool '{name}' exceed the {input_limit}-byte input limit"
            )

        # Pass only a small, predictable environment to the child. No shell is used.
        env = {"PYTHONIOENCODING": "utf-8"}
        for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP"):
            if key in os.environ:
                env[key] = os.environ[key]

        stdout_data = bytearray()
        stderr_tail = bytearray()
        stdout_exceeded = threading.Event()

        try:
            process = subprocess.Popen(
                [sys.executable, "-I", str(script.script_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(self.scripts_root),
                env=env,
            )
        except OSError as error:
            raise ToolProcessError(f"Could not start script tool '{name}': {error}") from error

        def read_stdout() -> None:
            assert process.stdout is not None
            while True:
                chunk = process.stdout.read(8192)
                if not chunk:
                    break
                remaining = output_limit - len(stdout_data)
                if remaining > 0:
                    stdout_data.extend(chunk[:remaining])
                if len(chunk) > remaining:
                    stdout_exceeded.set()

        def read_stderr() -> None:
            assert process.stderr is not None
            while True:
                chunk = process.stderr.read(8192)
                if not chunk:
                    break
                stderr_tail.extend(chunk)
                if len(stderr_tail) > 4000:
                    del stderr_tail[:-4000]

        def write_stdin() -> None:
            assert process.stdin is not None
            try:
                process.stdin.write(payload.encode("utf-8"))
                process.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
            finally:
                process.stdin.close()

        readers = [
            threading.Thread(target=read_stdout, daemon=True),
            threading.Thread(target=read_stderr, daemon=True),
        ]
        writer = threading.Thread(target=write_stdin, daemon=True)
        for thread in readers:
            thread.start()
        writer.start()

        try:
            return_code = process.wait(timeout=execution_timeout)
        except subprocess.TimeoutExpired as error:
            try:
                process.kill()
            except OSError:
                pass
            process.wait()
            writer.join(timeout=1)
            for thread in readers:
                thread.join(timeout=1)
            raise ToolTimeoutError(
                f"Script tool '{name}' exceeded {execution_timeout:g} seconds"
            ) from error

        writer.join(timeout=1)
        for thread in readers:
            thread.join(timeout=1)
        if any(thread.is_alive() for thread in readers):
            raise ToolProcessError(
                f"Script tool '{name}' left output streams open after exiting"
            )
        if stdout_exceeded.is_set():
            raise ToolProcessError(
                f"Script tool '{name}' exceeded the {output_limit}-byte stdout limit"
            )

        stderr = stderr_tail.decode("utf-8", errors="replace").strip()
        if return_code != 0:
            raise ToolProcessError(
                f"Script tool '{name}' exited with code {return_code}"
                + (f": {stderr}" if stderr else "")
            )
        try:
            stdout = stdout_data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ToolProcessError(
                f"Script tool '{name}' returned non-UTF-8 stdout"
            ) from error
        try:
            return json.loads(stdout)
        except json.JSONDecodeError as error:
            raise ToolProcessError(f"Script tool '{name}' must write exactly one JSON value to stdout") from error
