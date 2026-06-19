"""Metrics for regression models."""

from miniml._types import Vector
from miniml.utils.validation import validate_targets


def mean_squared_error(y_true: Vector, y_pred: Vector) -> float:
    validate_targets(y_true, y_pred)
    return sum(
        (prediction - target) ** 2
        for target, prediction in zip(y_true, y_pred)
    ) / len(y_true)