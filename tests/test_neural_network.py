import unittest

import numpy as np

from src.main import build_xor_dataset
from src.neural_network import NeuralNetwork
from src.optimizers import Adam
from src.utils import mean_squared_error


def loss_of(network, inputs, targets):
    probabilities, _ = network.forward_pass(inputs)
    return mean_squared_error(probabilities, targets)


class TestInitialisation(unittest.TestCase):
    def test_parameter_shapes(self):
        network = NeuralNetwork(input_size=3, hidden_size=5, output_size=2)
        self.assertEqual(network.parameters["w1"].shape, (3, 5))
        self.assertEqual(network.parameters["b1"].shape, (5,))
        self.assertEqual(network.parameters["w2"].shape, (5, 2))
        self.assertEqual(network.parameters["b2"].shape, (2,))

    def test_same_seed_gives_the_same_weights(self):
        first = NeuralNetwork(2, 4, 1, seed=7).parameters["w1"]
        second = NeuralNetwork(2, 4, 1, seed=7).parameters["w1"]
        third = NeuralNetwork(2, 4, 1, seed=8).parameters["w1"]
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, third))

    def test_rejects_invalid_sizes(self):
        with self.assertRaises(ValueError):
            NeuralNetwork(input_size=0, hidden_size=4, output_size=1)
        with self.assertRaises(ValueError):
            NeuralNetwork(input_size=2, hidden_size=4, output_size=-1)


class TestForwardPass(unittest.TestCase):
    def test_output_shape_and_range(self):
        inputs, _ = build_xor_dataset()
        network = NeuralNetwork(2, 4, 1, seed=1)
        probabilities, cache = network.forward_pass(inputs)
        self.assertEqual(probabilities.shape, (4, 1))
        self.assertTrue(np.all(probabilities > 0.0))
        self.assertTrue(np.all(probabilities < 1.0))
        self.assertEqual(cache["a1"].shape, (4, 4))
        self.assertEqual(cache["x"].shape, (4, 2))

    def test_accepts_a_single_sample(self):
        network = NeuralNetwork(2, 4, 1, seed=1)
        probabilities, _ = network.forward_pass([1.0, 0.0])
        self.assertEqual(probabilities.shape, (1, 1))

    def test_rejects_wrong_input_width(self):
        network = NeuralNetwork(2, 4, 1, seed=1)
        with self.assertRaises(ValueError):
            network.forward_pass(np.zeros((3, 3)))


class TestBackwardPass(unittest.TestCase):
    def test_gradient_shapes_match_parameters(self):
        inputs, targets = build_xor_dataset()
        network = NeuralNetwork(2, 3, 1, seed=2)
        _, cache = network.forward_pass(inputs)
        gradients = network.backward_pass(cache, targets)
        self.assertEqual(set(gradients), set(network.parameters))
        for name, gradient in gradients.items():
            self.assertEqual(gradient.shape, network.parameters[name].shape)

    def test_rejects_targets_with_the_wrong_shape(self):
        inputs, _ = build_xor_dataset()
        network = NeuralNetwork(2, 3, 1, seed=2)
        _, cache = network.forward_pass(inputs)
        with self.assertRaises(ValueError):
            network.backward_pass(cache, np.zeros((4, 2)))

    def test_gradients_match_finite_differences(self):
        inputs, targets = build_xor_dataset()
        network = NeuralNetwork(2, 3, 1, seed=3)
        _, cache = network.forward_pass(inputs)
        gradients = network.backward_pass(cache, targets)

        step = 1e-6
        for name, parameter in network.parameters.items():
            for index in np.ndindex(parameter.shape):
                original = parameter[index]
                parameter[index] = original + step
                plus = loss_of(network, inputs, targets)
                parameter[index] = original - step
                minus = loss_of(network, inputs, targets)
                parameter[index] = original

                numeric = (plus - minus) / (2.0 * step)
                self.assertAlmostEqual(
                    float(gradients[name][index]),
                    numeric,
                    delta=1e-6,
                    msg=f"gradient mismatch for {name}{index}",
                )


class TestTraining(unittest.TestCase):
    def test_loss_goes_down(self):
        inputs, targets = build_xor_dataset()
        network = NeuralNetwork(2, 6, 1, seed=0)
        losses = network.train(
            inputs, targets, epochs=800, optimizer=Adam(learning_rate=0.1)
        )
        self.assertEqual(len(losses), 800)
        early = float(np.mean(losses[:50]))
        late = float(np.mean(losses[-50:]))
        self.assertLess(late, early)
        self.assertLess(late, 0.1)

    def test_rejects_invalid_epochs(self):
        inputs, targets = build_xor_dataset()
        with self.assertRaises(ValueError):
            NeuralNetwork(2, 4, 1).train(inputs, targets, epochs=0)

    def test_learns_xor(self):
        inputs, targets = build_xor_dataset()
        network = NeuralNetwork(2, 8, 1, seed=0)
        network.train(inputs, targets, epochs=3000, optimizer=Adam(learning_rate=0.1))
        np.testing.assert_array_equal(network.predict(inputs), np.array([0, 1, 1, 0]))
        probabilities = network.predict_proba(inputs)
        self.assertLess(mean_squared_error(probabilities, targets), 0.05)


class TestPrediction(unittest.TestCase):
    def test_predict_proba_returns_probabilities(self):
        network = NeuralNetwork(2, 4, 1, seed=4)
        probabilities = network.predict_proba(np.zeros((5, 2)))
        self.assertEqual(probabilities.shape, (5, 1))

    def test_predict_returns_class_indices_for_multiple_outputs(self):
        network = NeuralNetwork(2, 4, 3, seed=4)
        predictions = network.predict(np.zeros((5, 2)))
        self.assertEqual(predictions.shape, (5,))
        self.assertTrue(np.all((predictions >= 0) & (predictions < 3)))


if __name__ == "__main__":
    unittest.main()
