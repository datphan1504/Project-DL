"""Import the built-in models and expose the model registry API."""

from src.models.registry import build_model, register_model
from src.models.resnet18 import build_resnet18
from src.models.simple_cnn import SimpleCNN

__all__ = ["SimpleCNN", "build_model", "build_resnet18", "register_model"]
