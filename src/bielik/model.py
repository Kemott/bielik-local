"""llama.cpp wrapper for local Bielik inference."""

import warnings
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from .config import DEFAULT_CONTEXT_SIZE
from .downloader import ensure_model
from .exceptions import (
    BackendUnavailableError,
    ModelGenerationError,
    ModelInitializationError,
)
from .hardware import supports_cuda
from .message import Message
from .response import ModelResponse

GpuMode = bool | Literal["auto"]


class BielikModel:
    """Own model loading and all communication with ``llama_cpp``."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        gpu: GpuMode = "auto",
        context_size: int = DEFAULT_CONTEXT_SIZE,
    ) -> None:
        """Load a GGUF model with the requested GPU policy."""
        if not (gpu is True or gpu is False or gpu == "auto"):
            raise ValueError("gpu must be True, False, or 'auto'")
        if (
            not isinstance(context_size, int)
            or isinstance(context_size, bool)
            or context_size <= 0
        ):
            raise ValueError("context_size must be a positive integer")

        try:
            from llama_cpp import Llama
        except (ImportError, OSError) as exc:
            raise BackendUnavailableError(
                "llama-cpp-python is not installed or could not be loaded. "
                "Install the project dependencies first."
            ) from exc

        resolved_model_path = ensure_model(model_path)
        self.model_path = resolved_model_path
        self.context_size = context_size

        cuda_available = supports_cuda()
        should_try_gpu = gpu is True or (gpu == "auto" and cuda_available)
        if gpu is True and not cuda_available:
            warnings.warn(
                "GPU was requested, but NVIDIA/CUDA support was not detected; "
                "loading the model on CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            should_try_gpu = False

        if should_try_gpu:
            try:
                self._model = self._create_model(
                    Llama, resolved_model_path, use_gpu=True
                )
                return
            except Exception as gpu_error:
                warnings.warn(
                    f"GPU model initialization failed; falling back to CPU: "
                    f"{gpu_error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                try:
                    self._model = self._create_model(
                        Llama, resolved_model_path, use_gpu=False
                    )
                    return
                except Exception as cpu_error:
                    raise ModelInitializationError(
                        "Model initialization failed on both GPU and CPU. "
                        f"GPU error: {gpu_error}; CPU error: {cpu_error}"
                    ) from cpu_error

        try:
            self._model = self._create_model(
                Llama, resolved_model_path, use_gpu=False
            )
        except Exception as exc:
            raise ModelInitializationError(
                f"Could not initialize the model on CPU: {exc}"
            ) from exc

    def _create_model(
        self,
        llama_class: Callable[..., Any],
        model_path: Path,
        use_gpu: bool,
    ) -> Any:
        """Create a llama.cpp instance for the selected backend."""
        options = {
            "model_path": str(model_path),
            "n_ctx": self.context_size,
            "verbose": False,
        }
        if use_gpu:
            options["n_gpu_layers"] = -1
        return llama_class(**options)

    def generate_response(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
        *,
        tool_choice: str = "auto",
    ) -> ModelResponse:
        """Generate a structured response, optionally enabling function tools."""
        options: dict[str, Any] = {
            "messages": [message.as_dict() for message in messages],
        }
        if tools:
            options["tools"] = [
                {"type": "function", "function": definition}
                for definition in tools
            ]
            options["tool_choice"] = tool_choice
        try:
            result = self._model.create_chat_completion(**options)
            return ModelResponse.from_chat_completion(result)
        except ValueError as exc:
            raise ModelGenerationError(
                f"llama.cpp returned an invalid structured response: {exc}"
            ) from exc
        except Exception as exc:
            raise ModelGenerationError(f"Model generation failed: {exc}") from exc

    def generate(self, messages: Sequence[Message]) -> str:
        """Generate one text response for the given conversation."""
        response = self.generate_response(messages)
        if response.content is None:
            raise ModelGenerationError(
                "llama.cpp returned tool calls when a text response was expected"
            )
        return response.content

    def close(self) -> None:
        """Release backend resources when the llama.cpp binding exposes close()."""
        close = getattr(self._model, "close", None)
        if callable(close):
            close()
