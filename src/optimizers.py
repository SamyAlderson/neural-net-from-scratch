"""Gradient-based optimizers working on plain dictionaries of arrays."""

import numpy as np


class Optimizer:
    """Base class: an optimizer turns gradients into a parameter update."""

    def __init__(self, learning_rate: float = 0.01) -> None:
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        self.learning_rate = float(learning_rate)

    def update(self, parameters: dict, gradients: dict) -> dict:
        """Return a new parameter dictionary, leaving the input untouched."""
        names = set(parameters)
        if names != set(gradients):
            raise ValueError("parameters and gradients must have the same keys")
        updated = {}
        for name in parameters:
            gradient = np.asarray(gradients[name], dtype=float)
            parameter = np.asarray(parameters[name], dtype=float)
            if gradient.shape != parameter.shape:
                raise ValueError(f"shape mismatch for parameter {name!r}")
            updated[name] = self._apply(name, parameter, gradient)
        return updated

    def _apply(self, name: str, parameter: np.ndarray, gradient: np.ndarray):
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic gradient descent, with optional heavy-ball momentum."""

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.0) -> None:
        super().__init__(learning_rate)
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        self.momentum = float(momentum)
        self._velocity: dict = {}

    def _apply(self, name, parameter, gradient):
        velocity = self.momentum * self._velocity.get(name, np.zeros_like(parameter))
        velocity = velocity - self.learning_rate * gradient
        self._velocity[name] = velocity
        return parameter + velocity


class Momentum(SGD):
    """SGD where the default is to keep a heavy-ball term switched on."""

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.9) -> None:
        super().__init__(learning_rate=learning_rate, momentum=momentum)


class RMSProp(Optimizer):
    """Root mean square propagation: scale each step by recent gradient energy."""

    def __init__(
        self,
        learning_rate: float = 0.001,
        decay: float = 0.9,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__(learning_rate)
        if not 0.0 <= decay < 1.0:
            raise ValueError("decay must be in [0, 1)")
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        self.decay = float(decay)
        self.epsilon = float(epsilon)
        self._cache: dict = {}

    def _apply(self, name, parameter, gradient):
        cache = self.decay * self._cache.get(name, np.zeros_like(parameter))
        cache = cache + (1.0 - self.decay) * gradient**2
        self._cache[name] = cache
        return parameter - self.learning_rate * gradient / (
            np.sqrt(cache) + self.epsilon
        )


class Adam(Optimizer):
    """Adam with bias correction, which is what makes it work on step one."""

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__(learning_rate)
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("beta values must be in [0, 1)")
        if epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self._first: dict = {}
        self._second: dict = {}
        self._steps: dict = {}

    def _apply(self, name, parameter, gradient):
        first = self.beta1 * self._first.get(name, np.zeros_like(parameter))
        first = first + (1.0 - self.beta1) * gradient
        second = self.beta2 * self._second.get(name, np.zeros_like(parameter))
        second = second + (1.0 - self.beta2) * gradient**2
        self._first[name] = first
        self._second[name] = second

        step = self._steps.get(name, 0) + 1
        self._steps[name] = step
        first_hat = first / (1.0 - self.beta1**step)
        second_hat = second / (1.0 - self.beta2**step)
        return parameter - self.learning_rate * first_hat / (
            np.sqrt(second_hat) + self.epsilon
        )
