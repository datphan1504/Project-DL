"""Register and construct model architectures by their configuration names."""

from collections.abc import Callable
from typing import Any, TypeVar

from torch import nn

_ModelFactory = Callable[..., nn.Module]
_Factory = TypeVar("_Factory", bound=_ModelFactory)
_MODELS: dict[str, _ModelFactory] = {}


def register_model(name: str) -> Callable[[_Factory], _Factory]:
    """Register a model constructor under a unique name.

    Args:
        name: Model name used by build_model.

    Returns:
        A decorator that registers and returns the original constructor.
    """

    def register(factory: _Factory) -> _Factory:
        if name in _MODELS:
            raise ValueError(f"Model {name!r} is already registered.")
        _MODELS[name] = factory
        return factory

    return register


def build_model(name: str, **kwargs: Any) -> nn.Module:
    """Construct a registered model.

    Args:
        name: Architecture name, such as the value of Config.model.
        **kwargs: Options passed to the selected constructor.

    Returns:
        Initialized model that returns class logits.

    Raises:
        ValueError: The model name is unknown.
    """
    if name not in _MODELS:
        available = ", ".join(sorted(_MODELS))
        raise ValueError(f"Unknown model {name!r}. Available: {available}.")
    return _MODELS[name](**kwargs)
