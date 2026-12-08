import unittest

import numpy as np

from src.activation_functions import (
    relu,
    relu_derivative,
    sigmoid,
    sigmoid_derivative,
    softmax,
    tanh,
    tanh_derivative,
)


def numeric_derivative(function, value, step=1e-6):
    return (function(value + step) - function(value - step)) / (2.0 * step)


class TestSigmoid(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(sigmoid(0.0), 0.5, places=12)
        self.assertAlmostEqual(sigmoid(1.0), 0.7310585786300049, places=12)
        self.assertAlmostEqual(sigmoid(-1.0), 0.2689414213699951, places=12)

    def test_symmetry(self):
        for value in (-3.5, -0.2, 0.0, 0.7, 4.0):
            self.assertAlmostEqual(
                float(sigmoid(-value)), 1.0 - float(sigmoid(value)), places=12
            )

    def test_extreme_inputs_do_not_overflow(self):
        # naive 1 / (1 + exp(-x)) raises an overflow warning here
        with np.errstate(over="raise"):
            self.assertEqual(float(sigmoid(-1000.0)), 0.0)
            self.assertEqual(float(sigmoid(1000.0)), 1.0)
            array = sigmoid(np.array([-1000.0, 1000.0]))
        self.assertTrue(np.all(np.isfinite(array)))

    def test_keeps_input_shape(self):
        array = np.zeros((2, 3))
        self.assertEqual(sigmoid(array).shape, (2, 3))


class TestRelu(unittest.TestCase):
    def test_scalar_cases(self):
        self.assertEqual(float(relu(-2.5)), 0.0)
        self.assertEqual(float(relu(0.0)), 0.0)
        self.assertEqual(float(relu(3.0)), 3.0)

    def test_keeps_array_shape_and_negatives(self):
        values = np.array([[-1.0, 0.0], [2.0, -3.0]])
        result = relu(values)
        self.assertEqual(result.shape, values.shape)
        np.testing.assert_array_equal(result, np.array([[0.0, 0.0], [2.0, 0.0]]))


class TestTanh(unittest.TestCase):
    def test_matches_numpy(self):
        values = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
        np.testing.assert_allclose(tanh(values), np.tanh(values))
        self.assertAlmostEqual(float(tanh(1.0)), 0.7615941559557649, places=12)

    def test_bounded(self):
        # tanh saturates: 5 stays strictly inside, 1000 collapses to the limit
        self.assertLess(float(tanh(5.0)), 1.0)
        self.assertGreater(float(tanh(-5.0)), -1.0)
        self.assertEqual(float(tanh(1000.0)), 1.0)
        self.assertEqual(float(tanh(-1000.0)), -1.0)


class TestSoftmax(unittest.TestCase):
    def test_sums_to_one(self):
        values = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        probabilities = softmax(values)
        np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(2))

    def test_shift_invariance_and_large_values(self):
        # exp(1000) would be infinite without the max-subtraction trick
        with np.errstate(over="raise"):
            shifted = softmax(np.array([1000.0, 1001.0, 1002.0]))
        np.testing.assert_allclose(shifted, softmax(np.array([0.0, 1.0, 2.0])))
        np.testing.assert_allclose(shifted.sum(), 1.0)

    def test_rejects_scalar(self):
        with self.assertRaises(ValueError):
            softmax(1.0)


class TestDerivatives(unittest.TestCase):
    def test_sigmoid_derivative_matches_analytic_formula(self):
        for value in (-2.0, -0.5, 0.0, 0.9, 3.0):
            expected = float(sigmoid(value)) * (1.0 - float(sigmoid(value)))
            self.assertAlmostEqual(
                float(sigmoid_derivative(value)), expected, places=12
            )

    def test_sigmoid_derivative_matches_finite_difference(self):
        for value in (-1.5, 0.0, 1.5):
            self.assertAlmostEqual(
                float(sigmoid_derivative(value)),
                float(numeric_derivative(sigmoid, value)),
                places=5,
            )

    def test_relu_derivative(self):
        np.testing.assert_array_equal(
            relu_derivative(np.array([-1.0, 0.0, 2.0])), np.array([0.0, 0.0, 1.0])
        )

    def test_tanh_derivative_matches_finite_difference(self):
        for value in (-1.5, 0.0, 1.5):
            self.assertAlmostEqual(
                float(tanh_derivative(value)),
                float(numeric_derivative(tanh, value)),
                places=5,
            )


if __name__ == "__main__":
    unittest.main()
