from dataclasses import dataclass
from typing import TYPE_CHECKING

from miniml.losses.base_loss import BaseLoss
from miniml.optimizers.base_optimizer import BaseOptimizer
from miniml._types import FeatureMatrix, Vector

if TYPE_CHECKING:
    from miniml.models.base_model import BaseModel


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for the training loop."""

    epochs: int = 1000
    patience: int | None = 20
    min_delta: float = 1e-6
    restore_best_weights: bool = True

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be greater than zero")
        if self.patience is not None and self.patience <= 0:
            raise ValueError("patience must be greater than zero or None")
        if self.min_delta < 0:
            raise ValueError("min_delta must not be negative")


class Trainer:
    """Coordinate a model, loss function, and optimizer."""

    def __init__(
        self,
        model: "BaseModel",
        loss_function: BaseLoss,
        optimizer: BaseOptimizer,
        config: TrainingConfig | None = None,
    ) -> None:
        self.model = model
        self.loss_function = loss_function
        self.optimizer = optimizer
        self.config = config or TrainingConfig()
        self.history: dict[str, list[float]] = {"loss": []}

    def fit(self, x_train: FeatureMatrix, y_train: Vector) -> dict[str, list[float]]:
        best_loss = float("inf")
        best_states = self.model.state_dict()
        remaining_patience = self.config.patience

        for _ in range(self.config.epochs):
            y_pred = self.model.forward(x_train)
            loss = self.loss_function.forward(y_train, y_pred)
            self.history["loss"].append(loss)

            if loss < best_loss - self.config.min_delta:
                best_states = self.model.state_dict()
                best_loss = loss
                remaining_patience = self.config.patience
            elif remaining_patience is not None:
                remaining_patience -= 1

            if remaining_patience == 0:
                break

            dloss_dy = self.loss_function.backward(y_train, y_pred)
            self.model.backward(dloss_dy, x_train)
            self.optimizer.step(self.model)

        if self.config.restore_best_weights:
            self.model.load_state_dict(best_states)
        return self.history
