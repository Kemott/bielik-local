"""Tests for local and child-process tool execution."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bielik.tools import ToolExecutionError, ToolExecutor, ToolProcessError, ToolRegistry, ToolTimeoutError, tool


class ToolExecutorTests(unittest.TestCase):
    def test_executes_registered_function(self):
        @tool
        def add(left: int, right: int = 0) -> int:
            return left + right
        executor = ToolExecutor(ToolRegistry([add]))
        self.assertEqual(executor.execute("add", {"left": 2, "right": 5}), 7)
        self.assertEqual(executor.names(), ("add",))

    def test_executes_script_using_json_stdin_stdout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "sum.py"
            script.write_text(
                "import json, sys\ndata = json.load(sys.stdin)\n"
                "json.dump({'total': data['left'] + data['right']}, sys.stdout)\n",
                encoding="utf-8",
            )
            executor = ToolExecutor(scripts_root=root)
            executor.register_script(
                "sum", "sum.py",
                description="Add two values in a child process.",
                parameters={
                    "type": "object",
                    "properties": {"left": {"type": "integer"}, "right": {"type": "integer"}},
                    "required": ["left", "right"],
                    "additionalProperties": False,
                },
            )
            self.assertEqual(executor.execute("sum", {"left": 8, "right": 9}), {"total": 17})
            self.assertEqual(executor.definitions()[0]["name"], "sum")

    def test_rejects_path_outside_scripts_root(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
            root = Path(directory)
            external = Path(outside) / "external.py"
            external.write_text("print('{}')", encoding="utf-8")
            executor = ToolExecutor(scripts_root=root)
            with self.assertRaises(ValueError):
                executor.register_script(
                    "external", external,
                    parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
                )

    def test_rejects_missing_script_and_bad_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executor = ToolExecutor(scripts_root=root)
            with self.assertRaises(FileNotFoundError):
                executor.register_script(
                    "missing", "missing.py",
                    parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
                )
            script = root / "echo.py"
            script.write_text("import json,sys\njson.dump(json.load(sys.stdin),sys.stdout)", encoding="utf-8")
            executor.register_script(
                "echo", script,
                parameters={"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"], "additionalProperties": False},
            )
            with self.assertRaises(ValueError):
                executor.execute("echo", {"unknown": "x"})

    def test_per_script_output_budget_overrides_executor_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "small.py"
            script.write_text("print('x' * 100)", encoding="utf-8")
            executor = ToolExecutor(scripts_root=root, max_output_bytes=1000)
            executor.register_script(
                "small", script,
                parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
                max_output_bytes=20,
            )
            with self.assertRaises(ToolProcessError):
                executor.execute("small")

    def test_per_script_timeout_overrides_executor_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "wait.py"
            script.write_text("import time\ntime.sleep(1)\nprint('{}')", encoding="utf-8")
            executor = ToolExecutor(scripts_root=root, timeout=5)
            executor.register_script(
                "wait", script,
                parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
                timeout=0.1,
            )
            with self.assertRaises(ToolTimeoutError):
                executor.execute("wait")

    def test_script_tools_require_approval_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "noop.py"
            script.write_text("print('{}')", encoding="utf-8")
            executor = ToolExecutor(scripts_root=root)
            executor.register_script(
                "noop", script,
                parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            )
            self.assertTrue(executor.requires_approval("noop"))

    def test_detects_duplicate_names_added_after_script_registration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "noop.py"
            script.write_text("print('{}')", encoding="utf-8")
            executor = ToolExecutor(scripts_root=root)
            executor.register_script(
                "duplicate", script,
                parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            )
            def duplicate() -> str:
                return "function"
            executor.registry.register(duplicate)
            with self.assertRaises(ValueError):
                executor.definitions()

    def test_rejects_malformed_script_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "noop.py"
            script.write_text("print('{}')", encoding="utf-8")
            executor = ToolExecutor(scripts_root=root)
            with self.assertRaises(ValueError):
                executor.register_script(
                    "noop", script,
                    parameters={"type": "object", "properties": {}, "required": ["missing"], "additionalProperties": False},
                )

    def test_rejects_unsupported_nested_schema_types(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "noop.py"
            script.write_text("print('{}')", encoding="utf-8")
            executor = ToolExecutor(scripts_root=root)
            with self.assertRaises(TypeError):
                executor.register_script(
                    "noop", script,
                    parameters={
                        "type": "object",
                        "properties": {"value": {"type": "made_up_type"}},
                        "required": ["value"],
                        "additionalProperties": False,
                    },
                )

    def test_script_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "fail.py"
            script.write_text("raise RuntimeError('expected failure')", encoding="utf-8")
            executor = ToolExecutor(scripts_root=root)
            executor.register_script(
                "fail", script,
                parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            )
            with self.assertRaises(ToolExecutionError):
                executor.execute("fail")

    def test_script_timeout_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "wait.py"
            script.write_text("import time\ntime.sleep(2)\nprint('{}')", encoding="utf-8")
            executor = ToolExecutor(scripts_root=root, timeout=0.1)
            executor.register_script(
                "wait", script,
                parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            )
            with self.assertRaises(ToolTimeoutError):
                executor.execute("wait")

    def test_script_stdout_limit_is_enforced_while_streaming(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "large.py"
            script.write_text("print('x' * 10000)", encoding="utf-8")
            executor = ToolExecutor(scripts_root=root, max_output_bytes=100)
            executor.register_script(
                "large", script,
                parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            )
            with self.assertRaises(ToolProcessError):
                executor.execute("large")

    def test_script_input_limit_is_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "echo.py"
            script.write_text("import json,sys\njson.dump(json.load(sys.stdin),sys.stdout)", encoding="utf-8")
            executor = ToolExecutor(scripts_root=root, max_input_bytes=20)
            executor.register_script(
                "echo", script,
                parameters={"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"], "additionalProperties": False},
            )
            with self.assertRaises(ToolProcessError):
                executor.execute("echo", {"value": "x" * 100})

    def test_script_must_return_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "bad_output.py"
            script.write_text("print('not json')", encoding="utf-8")
            executor = ToolExecutor(scripts_root=root)
            executor.register_script(
                "bad", script,
                parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            )
            with self.assertRaises(ToolExecutionError):
                executor.execute("bad")


if __name__ == "__main__":
    unittest.main()
