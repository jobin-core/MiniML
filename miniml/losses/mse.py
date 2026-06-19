from miniml.losses.base_loss import BaseLoss
from miniml.metrics.regression import mean_squared_error
from miniml._types import Vector
from miniml.utils.validation import validate_targets


class MeanSquaredError(BaseLoss):
    """Mean squared error loss."""

    def forward(self, y_true: Vector, y_pred: Vector) -> float:
        return mean_squared_error(y_true, y_pred)

    def backward(self, y_true: Vector, y_pred: Vector) -> list[float]:
        validate_targets(y_true, y_pred)
        sample_count = len(y_true)
        return [
            2.0 * (prediction - target) / sample_count
            for target, prediction in zip(y_true, y_pred)
        ]
