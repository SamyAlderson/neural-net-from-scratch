"""A one-hidden-layer feedforward network written with NumPy only."""

import numpy as np

from src.activation_functions import relu, relu_derivative, sigmoid, sigmoid_derivative
from src.utils import mean_squared_error, to_numpy


class NeuralNetwork:
    """Single hidden layer, ReLU inside, sigmoid outside, mean squared error."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        seed: int = 0,
    ) -> None:
        for label, value in (
            ("input_size", input_size),
            ("hidden_size", hidden_size),
            ("output_size", output_size),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{label} must be a positive integer")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.seed = seed

        rng = np.random.default_rng(seed)
        self.parameters = {
            "w1": rng.normal(0.0, np.sqrt(2.0 / input_size), (input_size, hidden_size)),
            # a small positive bias keeps ReLU units alive on non-negative
            # inputs: with zero biases every unit can switch off and stay off
            "b1": np.full(hidden_size, 0.1),
            "w2": rng.normal(
                0.0, np.sqrt(1.0 / hidden_size), (hidden_size, output_size)
            ),
            "b2": np.zeros(output_size),
        }

    def forward_pass(self, inputs) -> tuple[np.ndarray, dict]:
        """Return the output probabilities and the cache needed to backprop."""
        x = self._check_inputs(inputs)
        weights = self.parameters

        z1 = x @ weights["w1"] + weights["b1"]
        a1 = relu(z1)
        z2 = a1 @ weights["w2"] + weights["b2"]
        probs = sigmoid(z2)
        cache = {"x": x, "z1": z1, "a1": a1, "z2": z2, "probs": probs}
        return probs, cache

    def backward_pass(self, cache: dict, targets) -> dict:
        """Turn the cached activations into gradients for every parameter."""
        probs = cache["probs"]
        expected = to_numpy(targets)
        if expected.shape != probs.shape:
            raise ValueError(
                f"targets shape {expected.shape} does not match output {probs.shape}"
            )

        # the loss is a mean over every output, hence the 2 / size factor
        scale = 2.0 / expected.size
        delta2 = scale * (probs - expected) * sigmoid_derivative(cache["z2"])
        delta1 = (delta2 @ self.parameters["w2"].T) * relu_derivative(cache["z1"])
        return {
            "w1": cache["x"].T @ delta1,
            "b1": np.sum(delta1, axis=0),
            "w2": cache["a1"].T @ delta2,
            "b2": np.sum(delta2, axis=0),
        }

    def train(
        self,
        inputs,
        targets,
        epochs: int = 1000,
        optimizer=None,
        verbose: bool = False,
    ) -> list:
        """Fit the network, returning the loss measured before each update."""
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        x = self._check_inputs(inputs)
        expected = to_numpy(targets)
        if expected.shape[0] != x.shape[0]:
            raise ValueError("inputs and targets must contain the same number of rows")
        if optimizer is None:
            from src.optimizers import Adam

            optimizer = Adam(learning_rate=0.1)

        losses = []
        report_every = max(1, epochs // 10)
        for epoch in range(1, epochs + 1):
            probs, cache = self.forward_pass(x)
            losses.append(mean_squared_error(probs, expected))
            self.parameters = optimizer.update(
                self.parameters, self.backward_pass(cache, expected)
            )
            if verbose and (epoch == 1 or epoch % report_every == 0):
                print(f"epoch {epoch:5d} loss {losses[-1]:.6f}")
        return losses

    def predict_proba(self, inputs) -> np.ndarray:
        """Return the raw output probabilities."""
        probs, _ = self.forward_pass(inputs)
        return probs

    def predict(self, inputs) -> np.ndarray:
        """Return class indices, or rounded probabilities for a single output."""
        probs = self.predict_proba(inputs)
        if self.output_size == 1:
            return (probs.ravel() >= 0.5).astype(int)
        return np.argmax(probs, axis=1)

    def _check_inputs(self, inputs) -> np.ndarray:
        x = to_numpy(inputs)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != self.input_size:
            raise ValueError(
                f"expected a (rows, {self.input_size}) array, got {x.shape}"
            )
        return x
