"""Activation functions and their derivatives, implemented with NumPy only."""

import numpy as np


def _stable_sigmoid(z: np.ndarray) -> np.ndarray:
    """Sigmoid that never overflows, whichever branch of the curve we are on."""
    out = np.empty_like(z)
    positive = z >= 0.0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic sigmoid, mapping any real input to (0, 1)."""
    z = np.asarray(x, dtype=float)
    return _stable_sigmoid(z.reshape(-1)).reshape(z.shape)


def relu(x: np.ndarray) -> np.ndarray:
    """Rectified linear unit: negative inputs become zero."""
    z = np.asarray(x, dtype=float)
    return np.maximum(z, 0.0)


def tanh(x: np.ndarray) -> np.ndarray:
    """Hyperbolic tangent, mapping any real input to (-1, 1)."""
    return np.tanh(np.asarray(x, dtype=float))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Turn scores into a probability distribution along ``axis``."""
    z = np.asarray(x, dtype=float)
    if z.ndim == 0:
        raise ValueError("softmax needs at least one dimension")
    shifted = z - np.max(z, axis=axis, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=axis, keepdims=True)


def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
    """Derivative of the sigmoid with respect to its pre-activation."""
    s = sigmoid(x)
    return s * (1.0 - s)


def relu_derivative(x: np.ndarray) -> np.ndarray:
    """Derivative of ReLU: one where the pre-activation is positive."""
    return (np.asarray(x, dtype=float) > 0.0).astype(float)


def tanh_derivative(x: np.ndarray) -> np.ndarray:
    """Derivative of tanh with respect to its pre-activation."""
    t = tanh(x)
    return 1.0 - t * t
