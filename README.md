# neural-net-from-scratch

A small feed-forward neural network written with NumPy only — no PyTorch, no
TensorFlow, no autograd. The point is to have every derivative in the code
instead of hidden behind a framework.

It learns XOR in a few hundred epochs, which is the smallest problem that a
linear model cannot solve, so it is a decent smoke test for the backprop step.

## Architecture

```
input (2) -> dense 8, ReLU -> dense 1, sigmoid
```

- hidden activations: ReLU
- output activation: sigmoid (the loss is a mean squared error, so the output
  has to stay in `[0, 1]`)
- default optimiser: Adam, learning rate `0.1`
- weights: He initialisation for the first layer, Xavier for the second
- biases: `0.1` for the hidden layer. With zero biases and non-negative inputs
  every ReLU unit can switch off on the first batch and never come back, which
  shows up as a loss stuck at `0.125` — that is exactly `4 * 0.5**2 / 4`, four
  confident `0.5` predictions.

## Maths

For an input `x`, with `W1`, `b1`, `W2`, `b2`:

```
z1 = x @ W1 + b1
a1 = relu(z1)
z2 = a1 @ W2 + b2
p  = sigmoid(z2)
L  = mean((p - y) ** 2)
```

The backward pass is written by hand in `src/neural_network.py`:

```
dL/dp  = 2 * (p - y) / n
delta2 = dL/dp * sigmoid'(z2)
dW2    = a1.T @ delta2
db2    = sum(delta2, axis=0)
delta1 = (delta2 @ W2.T) * relu'(z1)
dW1    = x.T @ delta1
db1    = sum(delta1, axis=0)
```

The test suite checks those gradients against central finite differences, so a
mistake in the chain rule fails the build instead of quietly training a network
that does not learn.

## Install

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or newer (`int | None` annotations).

## Run

```bash
python -m src.main
```

Options: `--epochs`, `--hidden-size`, `--learning-rate`, `--seed`, `--verbose`.
The command exits with status `0` only when all four XOR outputs are correct,
so it can be used as a check in a script.

Real output of the default run (numpy 2.5.5, Python 3.12):

```
xor dataset: 4 samples, 2 inputs, 1 output
network: 2 -> 8 (relu) -> 1 (sigmoid), adam lr=0.1
epochs: 3000
final loss: 0.000002
predictions: [0 1 1 0]
expected:    [0 1 1 0]
correct: 4/4
xor solved
```

As a library:

```python
import numpy as np

from src import Adam, NeuralNetwork

inputs = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
targets = np.array([[0.0], [1.0], [1.0], [0.0]])

network = NeuralNetwork(input_size=2, hidden_size=8, output_size=1, seed=0)
network.train(inputs, targets, epochs=3000, optimizer=Adam(learning_rate=0.1))

print(network.predict(inputs))  # [0 1 1 0]
```

## Tests

```bash
python -m pytest -q
```

Or without pytest:

```bash
python -m unittest discover -s tests
```

What is covered: activation functions and their derivatives (`sigmoid`,
`relu`, `tanh`, `softmax` with the max-subtraction trick), one-hot encoding and
MSE helpers, the optimisers (SGD, momentum, RMSProp, Adam — including the bias
correction on the first step), gradient checking against finite differences,
XOR convergence, and the command line exit codes.

## Layout

```
src/activation_functions.py   sigmoid, relu, tanh, softmax + derivatives
src/utils.py                  to_numpy, one_hot, mean_squared_error
src/optimizers.py             SGD, Momentum, RMSProp, Adam
src/neural_network.py         forward pass, backward pass, training loop
src/main.py                   XOR demo and CLI
tests/                        unittest test cases
```

## Limitations

- dense layers only, no convolutions, no batches beyond one full dataset pass
- the loss is MSE with a sigmoid output; for real classification use
  cross-entropy with softmax
- no GPU, no vectorisation tricks beyond plain NumPy, no checkpointing
- no `scipy` or `matplotlib` dependency: this is not a plotting demo

## Licence

MIT — see `LICENSE`.
