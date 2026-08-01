import copy
from abc import ABC, abstractmethod
from typing import Any

class BaseModel(ABC):
    """Abstract base class for all machine learning models in MiniML."""

    def __init__(self) -> None:
        self.states: dict[str, Any] = {}
        self.grads: dict[str, Any] = {}

    def state_dict(self) -> dict[str, Any]:
        """Return a deep copy of the model parameters."""
        return copy.deepcopy(self.states)

    def load_state_dict(self, states: dict[str, Any]) -> None:
        """Replace the model parameters with a copy of ``states``."""
        self.states = copy.deepcopy(states)

    @abstractmethod
    def forward(self, x: Any) -> Any:
        """Perform the forward pass of the model."""
        raise NotImplementedError

    @abstractmethod
    def backward(self, gradient: Any, x: Any) -> None:
        """Compute parameter gradients for a batch."""
        raise NotImplementedError

    @abstractmethod
    def fit(self, x: Any, y: Any, **kwargs: Any) -> "BaseModel":
        """Train the model on the provided data."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, x: Any) -> Any:
        """Predict outputs for the given inputs."""
        raise NotImplementedError
