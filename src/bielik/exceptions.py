"""Exceptions raised by the Bielik library."""


class BielikError(Exception):
    """Base exception for library errors."""


class ModelPathError(BielikError):
    """The supplied model path does not point to a model file."""


class ModelDownloadError(BielikError):
    """The default model could not be downloaded."""


class BackendUnavailableError(BielikError):
    """The llama.cpp Python backend is not installed or loadable."""


class ModelInitializationError(BielikError):
    """The model could not be initialized on the available backend."""


class ModelGenerationError(BielikError):
    """The model failed to produce a text response."""
