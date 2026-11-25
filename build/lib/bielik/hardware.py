"""Best-effort NVIDIA and llama.cpp CUDA capability detection."""

import importlib
import shutil
import subprocess


def has_nvidia() -> bool:
    """Return whether ``nvidia-smi`` reports an available NVIDIA GPU."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return False

    try:
        result = subprocess.run(
            [executable, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            check=False,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and bool(result.stdout.strip())


def supports_cuda() -> bool:
    """Return whether NVIDIA hardware and the installed backend support offload."""
    if not has_nvidia():
        return False

    try:
        bindings = importlib.import_module("llama_cpp.llama_cpp")
        supports_offload = getattr(bindings, "llama_supports_gpu_offload", None)
        return callable(supports_offload) and bool(supports_offload())
    except (ImportError, OSError, RuntimeError):
        return False
