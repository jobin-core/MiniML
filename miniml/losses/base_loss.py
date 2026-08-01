from abc import ABC, abstractmethod

from miniml._types import Vector

class BaseLoss(ABC):
    """Abstract base class for all loss functions in MiniML."""

    @abstractmethod
    def forward(self, y_true: Vector, y_pred: Vector) -> float:
        """Compute the scalar loss."""
        raise NotImplementedError

    @abstractmethod
    def backward(self, y_true: Vector, y_pred: Vector) -> list[float]:
        """Compute the loss gradient with respect to predictions."""
        raise NotImplementedError
