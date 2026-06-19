"""Input validation shared by models, losses, and metrics."""

from miniml._types import FeatureMatrix, Vector


def validate_feature_matrix(x: FeatureMatrix) -> tuple[int, int]:
    """Validate a feature-major matrix and return (features, samples)."""
    if not x:
        raise ValueError("x must contain at least one feature")
    if not x[0]:
        raise ValueError("x must contain at least one sample")

    sample_count = len(x[0])
    if any(len(feature) != sample_count for feature in x):
        raise ValueError("all features in x must contain the same number of samples")

    return len(x), sample_count


def validate_targets(y_true: Vector, y_pred: Vector) -> None:
    """Validate two target vectors used by a loss or metric."""
    if not y_true or not y_pred:
        raise ValueError("target vectors must not be empty")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")


def validate_training_data(x: FeatureMatrix, y: Vector) -> tuple[int, int]:
    """Validate feature-major training data and return its dimensions."""
    feature_count, sample_count = validate_feature_matrix(x)
    if len(y) != sample_count:
        raise ValueError(
            f"x contains {sample_count} samples but y contains {len(y)} targets"
        )
    return feature_count, sample_count
