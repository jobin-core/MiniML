from miniml.optimizers.base_optimizer import BaseOptimizer
from miniml.models.base_model import BaseModel

class GradientDescent(BaseOptimizer):
    """Full-batch gradient descent optimizer."""

    def __init__(self, learning_rate: float = 0.01) -> None:
        if learning_rate <= 0:
            raise ValueError("learning_rate must be greater than zero")
        self.learning_rate = float(learning_rate)

    def step(self, model: BaseModel) -> None:
        for name, parameter in model.states.items():
            if name not in model.grads:
                raise ValueError(f"Missing gradient for parameter {name!r}")

            gradient = model.grads[name]
            if isinstance(parameter, list):
                if not isinstance(gradient, list) or len(parameter) != len(gradient):
                    raise ValueError(f"Gradient shape does not match parameter {name!r}")
                model.states[name] = [
                    value - self.learning_rate * grad
                    for value, grad in zip(parameter, gradient)
                ]
            else:
                model.states[name] = parameter - self.learning_rate * gradient
