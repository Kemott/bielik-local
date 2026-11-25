"""Default model and storage configuration."""

from pathlib import Path

DEFAULT_REPOSITORY = "speakleash/Bielik-11B-v3.1-Instruct-GGUF"
DEFAULT_FILENAME = "Bielik-11B-v3.1-Instruct.Q4_K_M.gguf"
MODELS_DIRECTORY = Path.home() / ".bielik" / "models"
DEFAULT_CONTEXT_SIZE = 8192
