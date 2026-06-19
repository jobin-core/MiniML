# MiniML

MiniML is a small, dependency-free machine-learning library intended for
learning how models, losses, optimizers, and training loops fit together.

## Quick start

```python
from miniml import LinearRegression

x_train = [
    [1, 2, 3, 4],
    [2, 1, 4, 3],
]
y_train = [8, 7, 18, 17]

model = LinearRegression(random_state=42)
model.fit(x_train, y_train, epochs=2000, learning_rate=0.01)

predictions = model.predict([[5, 6], [6, 5]])
print(predictions)
print(model.coefficients_, model.intercept_)
print(model.history_["loss"][-1])
```

## Package layout

```text
miniml/
├── engine/       # Reusable training loop and configuration
├── losses/       # Loss interfaces and implementations
├── metrics/      # Model evaluation functions
├── models/       # Estimator interfaces and implementations
├── optimizers/   # Parameter update algorithms
└── utils/        # Shared input validation
```

The package-level API exposes the common classes and metrics:

```python
from miniml import (
    GradientDescent,
    LinearRegression,
    MeanSquaredError,
    mean_squared_error,
)
```
