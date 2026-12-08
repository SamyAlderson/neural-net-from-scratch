"""Small array helpers shared by the model, the demo and the tests."""

import numpy as np


def to_numpy(x) -> np.ndarray:
    """Return ``x`` as a float64 array, rejecting strings and ragged input."""
    if isinstance(x, (str, bytes)):
        raise TypeError("expected an array of numbers, not text")
    array = np.array(x, dtype=float)
    return array


def one_hot(labels, num_classes: int | None = None) -> np.ndarray:
    """Encode integer labels as one-hot rows."""
    array = np.asarray(labels)
    if array.ndim != 1:
        raise ValueError("labels must be a one-dimensional sequence")
    if not np.issubdtype(array.dtype, np.integer):
        if not np.all(np.equal(np.mod(array, 1), 0)):
            raise ValueError("labels must be integers")
        array = array.astype(int)
    if np.any(array < 0):
        raise ValueError("labels must not be negative")
    classes = int(array.max()) + 1 if num_classes is None else int(num_classes)
    if classes <= 0:
        raise ValueError("num_classes must be positive")
    if np.any(array >= classes):
        raise ValueError("label out of range for the requested number of classes")
    encoded = np.zeros((array.size, classes), dtype=float)
    encoded[np.arange(array.size), array] = 1.0
    return encoded


def mean_squared_error(predictions, targets) -> float:
    """Mean of the squared element-wise differences."""
    predicted = to_numpy(predictions)
    expected = to_numpy(targets)
    if predicted.shape != expected.shape:
        raise ValueError(
            f"shape mismatch: predictions {predicted.shape} vs targets {expected.shape}"
        )
    return float(np.mean((predicted - expected) ** 2))
