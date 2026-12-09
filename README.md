# bielik-local

A small Python library for running local Bielik GGUF language models through
[`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python).

> **Current status:** version 0.1.0. The public API currently provides a
> conversational `Agent.ask()` interface. Tool registration and autonomous
> tool execution are planned, but are not implemented yet.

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

## Development

Clone the repository and install it in editable mode with its dependencies:

```bash
git clone https://github.com/Kemott/bielik-local.git
cd bielik-local
python -m pip install -e .
```

Run the current test suite:

```bash
python -m unittest discover -s tests -v
```

## Roadmap

- Tool definitions and argument schemas
- Tool registry and controlled execution
- Tool execution in isolated child processes
- Structured model responses and tool-call messages
- A bounded agent loop with execution limits and approval hooks

The existing `Agent.ask()` API is intended to remain backward-compatible.

## License

See the repository license information before redistributing this project.
