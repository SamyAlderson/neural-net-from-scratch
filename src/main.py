"""Train a small network on XOR and say whether it actually learned it."""

import argparse

import numpy as np

from src.neural_network import NeuralNetwork
from src.optimizers import Adam
from src.utils import mean_squared_error


def build_xor_dataset() -> tuple[np.ndarray, np.ndarray]:
    """The four XOR points, with targets shaped like the network output."""
    inputs = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    targets = np.array([[0.0], [1.0], [1.0], [0.0]])
    return inputs, targets


def run_demo(
    epochs: int = 3000,
    learning_rate: float = 0.1,
    hidden_size: int = 8,
    seed: int = 0,
    verbose: bool = False,
) -> int:
    """Train on XOR, print the real numbers, return 0 only when XOR is solved."""
    inputs, targets = build_xor_dataset()
    network = NeuralNetwork(
        input_size=2,
        hidden_size=hidden_size,
        output_size=1,
        seed=seed,
    )
    optimizer = Adam(learning_rate=learning_rate)
    network.train(inputs, targets, epochs=epochs, optimizer=optimizer, verbose=verbose)

    probabilities = network.predict_proba(inputs)
    predictions = network.predict(inputs)
    expected = targets.ravel().astype(int)
    loss = mean_squared_error(probabilities, targets)

    print("xor dataset: 4 samples, 2 inputs, 1 output")
    print(f"network: 2 -> {hidden_size} (relu) -> 1 (sigmoid), adam lr={learning_rate}")
    print(f"epochs: {epochs}")
    print(f"final loss: {loss:.6f}")
    print(f"predictions: {predictions}")
    print(f"expected:    {expected}")
    matches = int(np.sum(predictions == expected))
    print(f"correct: {matches}/4")
    if matches == len(expected):
        print("xor solved")
        return 0
    print("xor not solved with these hyperparameters")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a tiny network on XOR")
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--hidden-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    return run_demo(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        hidden_size=args.hidden_size,
        seed=args.seed,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    raise SystemExit(main())
