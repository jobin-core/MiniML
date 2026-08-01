from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from miniml.models.base_model import BaseModel

class BaseOptimizer(ABC):
    """Interface implemented by parameter optimizers."""

    @abstractmethod
    def step(self, model: "BaseModel") -> None:
        """Update a model's parameters using its current gradients."""
        raise NotImplementedError
