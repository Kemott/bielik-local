# bielik-local

A Python library for model-agnostic agents, structured tool execution and local
Bielik GGUF inference through [`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python).

> **Current status:** version 0.1.0. The library provides a conversational
> `Agent.ask()` interface, typed tool definitions, a tool registry and an
> executor for in-process functions and explicitly registered Python scripts.
> The agent can request registered tools through structured function calls and execute them in a bounded loop.

## Requirements

- Python 3.10+
- For local inference only: a compatible GGUF model and the optional
  `llama-cpp-python` backend

## Installation

Install the lightweight core package:

```bash
pip install bielik-local
```

The core package includes the agent, tool execution and OpenAI-compatible HTTP
providers. To enable local GGUF inference and automatic model downloads, install
the optional local dependencies:

```bash
pip install "bielik-local[local]"
```

The first local initialization without an explicit model path downloads the
default GGUF model from Hugging Face into `~/.bielik/models`.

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

## Model providers

The `Agent` depends on a provider interface rather than directly on llama.cpp.
The default remains the local Bielik model, so existing calls continue to work:

```python
from bielik import Agent

agent = Agent(model_path="./models/bielik.gguf", gpu="auto")
print(agent.ask("Hello"))
```

You can inject another provider without changing the agent or its tool registry.
The built-in `APIModelProvider` speaks the OpenAI-compatible chat-completions
protocol; it can connect to hosted APIs or a self-hosted inference server.
`RemoteGPUProvider` is a semantic specialization for an OpenAI-compatible
remote GPU endpoint.

```python
import os
from bielik import Agent, APIModelProvider

provider = APIModelProvider(
    model="your-model",
    base_url="https://api.example.com/v1",
    api_key=os.environ["MODEL_API_KEY"],
    timeout=60,
)
agent = Agent(
    system_prompt="Answer in Polish.",
    provider=provider,
)
print(agent.ask("Explain tool calling."))
```

For a local OpenAI-compatible server, the API key can be omitted:

```python
from bielik import Agent, RemoteGPUProvider

provider = RemoteGPUProvider(
    model="bielik",
    base_url="http://127.0.0.1:8000/v1",
)
agent = Agent(provider=provider)
```

The HTTP provider uses only the Python standard library and limits response
bodies to 10 MB by default (`max_response_bytes` is configurable). The remote
server must implement the OpenAI chat-completions message and function-tool
format. Keep credentials in environment variables or a secret manager, never
in source code. Provider endpoints are trusted configuration; do not allow an
untrusted model to choose or modify the endpoint.

## Conversation

Each `Agent` instance retains its conversation history. Use `clear()` to
start a new conversation while preserving the system prompt. Use `close()`
or a context manager to release provider resources when finished:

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
    timeout=10,
    max_input_bytes=100_000,
    max_output_bytes=100_000,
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

The default input and stdout limits are 1 MB each; each script can override
its timeout and input/output limits at registration. Stdout is drained while
the child runs so retained output memory stays bounded. Stderr is retained
only as a short diagnostic tail.

**Security note:** a child process is not a complete security sandbox. A
registered script still runs with the operating-system permissions of the
parent application. The timeout terminates the direct child process, not
necessarily any descendants it may have created. Register only trusted scripts;
use OS-level sandboxing, process-tree controls and resource limits before
executing untrusted code.


### Model-driven tool execution

The agent can use the registered tools in a bounded loop. The model chooses
which registered function to call; the application remains responsible for
which tools are registered and which operations require approval. In-process
functions execute synchronously in the agent's process and are trusted code;
they cannot be forcibly interrupted by the agent's wall-clock budget. Use
script tools when a separate process and a per-script timeout are needed.

```python
from bielik import Agent, ToolExecutor, ToolRegistry, tool

@tool
def lookup_order(order_id: str) -> str:
    """Look up an order by its identifier."""
    return f"Order {order_id}: in progress"

executor = ToolExecutor(ToolRegistry([lookup_order]))
agent = Agent(system_prompt="Use available tools when they help answer the user.")

answer = agent.ask_with_tools(
    "Check order A-123.",
    executor,
    max_iterations=5,
    max_tool_calls=10,
    max_duration_seconds=120,
    max_tool_result_bytes=1_000_000,
    checkpoint_callback=lambda state: agent.save_state("./state/assistant.json"),
)
print(answer)
```

Mark an operation as requiring approval:

```python
@tool(requires_approval=True)
def cancel_order(order_id: str) -> str:
    """Cancel an order."""
    return f"Cancelled {order_id}"

# Register it with the executor before asking the model to use it.
executor = ToolExecutor(ToolRegistry([cancel_order]))

# The agent will not execute this tool unless the callback explicitly approves it.
answer = agent.ask_with_tools(
    "Cancel order A-123.",
    executor,
    approval_callback=lambda name, arguments: False,
)
```

Script tools require approval by default. The callback receives the tool name
and validated arguments. If no callback is supplied, approval-required tools
are denied. The loop stops at its configured iteration limit and raises
`ToolLoopLimitError`; individual tool failures are returned to the model as
structured error results.

Each tool loop also accepts execution budgets:

- `max_iterations`: maximum model turns in one tool-using request.
- `max_tool_calls`: maximum approved tool executions.
- `max_duration_seconds`: wall-clock budget checked between model/tool operations.
- `max_tool_result_bytes`: maximum combined serialized tool-result data passed
  back into the conversation.

The optional `checkpoint_callback` receives a JSON-serializable conversation
snapshot after each model response and tool result. Persisting these snapshots
reduces lost progress after an interruption. Tool side effects should still be
idempotent: a process can fail after an external action succeeds but before its
result checkpoint is durably written.

### Saving and restoring a conversation

The agent can export or save its conversation history as JSON and restore it
later. The file contains message history and tool-call metadata, but not the
model weights, registered tool implementations, pending operating-system
processes, or a full resumable organization task.

```python
agent.save_state("./state/assistant.json")

# After creating an Agent with the desired model:
agent.load_state("./state/assistant.json")
```

Saving uses an atomic file replacement so an interrupted write is less likely
to leave a partially written checkpoint. The state format is versioned.

## Scope boundary

This package is the execution engine for an individual agent. It provides
model access, conversation state, tool registration/execution, approval hooks
and bounded tool-use loops. It does not manage employee hierarchies, projects,
task queues, organizational permissions, hiring or company-level budgets.
Those responsibilities belong in a separate orchestration layer such as the
planned `ai-organization` package.

Conversation checkpoints preserve the agent's message history and tool-call
metadata. They do not by themselves guarantee exactly-once execution of
external side effects or resume a suspended operating-system process. The
application/orchestration layer must own task state, idempotency and recovery.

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

- Full task-level checkpoints, execution budgets and resumable tool workflows
- Stronger OS-level process-tree isolation and sandbox integration

The existing `Agent.ask()` API remains unchanged and backward-compatible.

## License

A license has not yet been selected for this repository. Do not assume that
redistribution or reuse is permitted until the project owner adds a license.
