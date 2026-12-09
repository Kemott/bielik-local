"""Model provider interfaces and implementations."""
from .base import ModelProvider
from .local import BielikLocalProvider

__all__ = ["ModelProvider", "BielikLocalProvider"]
