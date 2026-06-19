import random

from miniml._types import FeatureMatrix, Vector
from miniml.engine.trainer import Trainer, TrainingConfig
from miniml.losses.base_loss import BaseLoss
from miniml.losses.mse import MeanSquaredError
from miniml.models.base_model import BaseModel
from miniml.optimizers.base_optimizer import BaseOptimizer
from miniml.optimizers.gradient_descent import GradientDescent
from miniml.utils.validation import validate_feature_matrix, validate_training_data

class LinearRegression(BaseModel):
    """Linear regression trained with gradient descent.

    MiniML matrices are feature-major: ``x[feature][sample]``.
    """

    def __init__(
        self,
        *,
        loss: BaseLoss | None = None,
        optimizer: BaseOptimizer | None = None,
        random_state: int | None = None,
    ) -> None:
        super().__init__()
        self.loss_function = loss or MeanSquaredError()
        self.optimizer = optimizer or GradientDescent()
        self.random_state = random_state
        self.history_: dict[str, list[float]] = {"loss": []}
        self.n_features_in_: int | None = None

    @property
    def coefficients_(self) -> list[float]:
        self._require_fitted()
        return self.states["weight"].copy()

    @property
    def intercept_(self) -> float:
        self._require_fitted()
        return float(self.states["bias"])

    def forward(self, x: FeatureMatrix) -> list[float]:
        feature_count, sample_count = validate_feature_matrix(x)
        self._require_fitted()
        if feature_count != self.n_features_in_:
            raise ValueError(
                f"expected {self.n_features_in_} features, received {feature_count}"
            )

        return [
            sum(
                x[feature_index][sample_index]
                * self.states["weight"][feature_index]
                for feature_index in range(feature_count)
            )
            + self.states["bias"]
            for sample_index in range(sample_count)
        ]

    def backward(self, gradient: Vector, x: FeatureMatrix) -> None:
        _, sample_count = validate_feature_matrix(x)
        if len(gradient) != sample_count:
            raise ValueError("prediction gradient must match the number of samples")
        self.grads["weight"] = [
            sum(grad * value for grad, value in zip(gradient, feature))
            for feature in x
        ]
        self.grads["bias"] = sum(gradient)

    def fit(
        self,
        x_train: FeatureMatrix,
        y_train: Vector,
        *,
        epochs: int = 1000,
        learning_rate: float | None = None,
        patience: int | None = 20,
        min_delta: float = 1e-6,
    ) -> "LinearRegression":
        feature_count, _ = validate_training_data(x_train, y_train)
        if learning_rate is not None:
            if learning_rate <= 0:
                raise ValueError("learning_rate must be greater than zero")
            if not hasattr(self.optimizer, "learning_rate"):
                raise ValueError("the configured optimizer does not expose learning_rate")
            self.optimizer.learning_rate = float(learning_rate)

        self._initialize_parameters(feature_count)
        trainer = Trainer(
            self,
            self.loss_function,
            self.optimizer,
            TrainingConfig(
                epochs=epochs,
                patience=patience,
                min_delta=min_delta,
            ),
        )
        self.history_ = trainer.fit(x_train, y_train)
        return self

    def predict(self, x_values: FeatureMatrix) -> list[float]:
        return self.forward(x_values)

    def _initialize_parameters(self, feature_count: int) -> None:
        generator = random.Random(self.random_state)
        self.states = {
            "weight": [generator.uniform(-1.0, 1.0) for _ in range(feature_count)],
            "bias": generator.uniform(-1.0, 1.0),
        }
        self.grads = {}
        self.n_features_in_ = feature_count

    def _require_fitted(self) -> None:
        if self.n_features_in_ is None or "weight" not in self.states:
            raise RuntimeError("model must be fitted before prediction")
