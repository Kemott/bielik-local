"""Download and resolve local Bielik GGUF models."""

from pathlib import Path

from .config import DEFAULT_FILENAME, DEFAULT_REPOSITORY, MODELS_DIRECTORY
from .exceptions import ModelDownloadError, ModelPathError


def ensure_model(model_path: str | Path | None = None) -> Path:
    """Return a local model path, downloading the default model if necessary."""
    if model_path is not None:
        path = Path(model_path).expanduser()
        if not path.is_file():
            raise ModelPathError(f"Model file does not exist: {path}")
        return path.resolve()

    MODELS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    local_model = MODELS_DIRECTORY / DEFAULT_FILENAME
    if local_model.is_file():
        return local_model

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ModelDownloadError(
            "The default model requires huggingface-hub. "
            "Install the project dependencies and try again."
        ) from exc

    try:
        downloaded_path = hf_hub_download(
            repo_id=DEFAULT_REPOSITORY,
            filename=DEFAULT_FILENAME,
            local_dir=str(MODELS_DIRECTORY),
        )
    except Exception as exc:
        raise ModelDownloadError(
            f"Could not download {DEFAULT_FILENAME} from "
            f"{DEFAULT_REPOSITORY}: {exc}"
        ) from exc

    downloaded_model = Path(downloaded_path)
    if not downloaded_model.is_file():
        raise ModelDownloadError(
            f"Download completed without a model file: {downloaded_model}"
        )
    return downloaded_model
