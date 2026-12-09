# bielik-local

A small Python library for running local Bielik GGUF language models through
[`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python).

> **Current status:** version 0.1.0. The library provides a conversational
> `Agent.ask()` interface, typed tool definitions, a tool registry and an
> executor for in-process functions and explicitly registered Python scripts.
> Model-driven tool calling and the autonomous agent loop are not implemented yet.

## Requirements

- Python 3.10+
- A compatible GGUF model
- A working `llama-cpp-python` installation

## Installation

Install from PyPI:

```bash
pip install bielik-local
```

The first initialization without an explicit model path downloads the default
GGUF model from Hugging Face into `~/.bielik/models`.

## Basic usage

```python
from bielik import Agent

agent = Agent(
    system_prompt="You are a helpful assistant. Answer in Polish.",
    gpu="auto",
)

answer = agent.ask("Wyjaśnij, czym jest model językowy.")
print(answer)
```

To use an existing GGUF file:

```python
agent = Agent(
    model_path="./models/model.gguf",
    gpu=False,
    context_size=8192,
)
```

## GPU selection

The `gpu` argument accepts:

- `"auto"` (default): attempt CUDA offload when NVIDIA and backend support
  are detected; fall back to CPU if GPU initialization fails.
- `True`: request GPU offload when CUDA support is detected; otherwise use CPU.
- `False`: use CPU.

GPU acceleration depends on how `llama-cpp-python` was installed and built.

## Conversation

Each `Agent` instance retains its conversation history. Use `clear()` to
start a new conversation while preserving the system prompt:

```python
agent.clear()
```

## Tools

Define tools with the decorator or register ordinary typed Python functions.
Parameters need supported type annotations so the library can generate a JSON
Schema definition and validate arguments before invocation.

```python
from bielik.tools import ToolRegistry, ToolExecutor, tool

@tool
def add(left: int, right: int = 0) -> int:
    """Add two numbers."""
    return left + right

executor = ToolExecutor(ToolRegistry([add]))
print(executor.definitions())
print(executor.execute("add", {"left": 2, "right": 3}))
```

Supported annotations include strings, integers, numbers, booleans, null,
lists, string-keyed dictionaries, unions/optional values and `Literal` choices.
Unknown or incorrectly typed arguments are rejected before the function runs.

### Python scripts in child processes

A script tool must be explicitly registered by trusted application code. It
receives one JSON object on standard input and must write exactly one JSON value
to standard output. Diagnostic output belongs on standard error.

```python
from pathlib import Path
from bielik.tools import ToolExecutor

executor = ToolExecutor(
    scripts_root=Path("./trusted_tools"),
    timeout=15,
)

executor.register_script(
    "calculate",
    "calculate.py",
    description="Calculate a value in a child process.",
    parameters={
        "type": "object",
        "properties": {"value": {"type": "integer"}},
        "required": ["value"],
        "additionalProperties": False,
    },
)

result = executor.execute("calculate", {"value": 21})
```

Example `trusted_tools/calculate.py`:

```python
import json
import sys

arguments = json.load(sys.stdin)
json.dump({"result": arguments["value"] * 2}, sys.stdout)
```

Script paths must resolve inside `scripts_root`. The executor does not invoke
a shell, starts Python in isolated mode, passes a restricted environment, checks
the exit code, validates JSON input and output, and enforces a timeout.

**Security note:** a child process is not a complete security sandbox. A
registered script still runs with the operating-system permissions of the
parent application. Register only trusted scripts; use OS-level sandboxing and
resource limits before executing untrusted code. The current output-size check
is applied after the subprocess has completed, so it is not a hard memory limit.

## Development

Clone the repository and install it in editable mode:

```bash
git clone https://github.com/Kemott/bielik-local.git
cd bielik-local
python -m pip install -e .
```

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

## Roadmap

- Structured model responses and tool-call messages
- A bounded agent loop with iteration limits, approval hooks and execution budgets
- Persistent execution state and resumable agent work

The existing `Agent.ask()` API remains unchanged and backward-compatible.

## License

See the repository license information before redistributing this project.
