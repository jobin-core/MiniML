"""MiniML: small, dependency-free machine-learning building blocks."""

from miniml.losses import MeanSquaredError
from miniml.metrics import mean_squared_error
from miniml.models import LinearRegression
from miniml.optimizers import GradientDescent

__version__ = "0.1.0"

__all__ = [
    "GradientDescent",
    "LinearRegression",
    "MeanSquaredError",
    "mean_squared_error",
]
