"""Loss functions."""

from miniml.losses.base_loss import BaseLoss
from miniml.losses.mse import MeanSquaredError

__all__ = ["BaseLoss", "MeanSquaredError"]
