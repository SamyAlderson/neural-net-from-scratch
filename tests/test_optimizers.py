import unittest

import numpy as np

from src.optimizers import SGD, Adam, Momentum, RMSProp


def quadratic(parameter):
    """f(x) = x**2, whose gradient is 2 * x."""
    return parameter**2


class TestSGD(unittest.TestCase):
    def test_moves_against_the_gradient(self):
        parameters = {"w": np.array([1.0])}
        gradients = {"w": np.array([0.5])}
        updated = SGD(learning_rate=0.1).update(parameters, gradients)
        np.testing.assert_allclose(updated["w"], np.array([0.95]))

    def test_does_not_mutate_the_inputs(self):
        parameters = {"w": np.array([1.0])}
        gradients = {"w": np.array([0.5])}
        SGD(learning_rate=0.1).update(parameters, gradients)
        np.testing.assert_allclose(parameters["w"], np.array([1.0]))

    def test_converges_on_a_quadratic(self):
        optimizer = SGD(learning_rate=0.1)
        parameters = {"x": np.array([1.0])}
        history = []
        for _ in range(60):
            gradients = {"x": 2.0 * parameters["x"]}
            parameters = optimizer.update(parameters, gradients)
            history.append(parameters["x"].item())
        self.assertLess(parameters["x"].item(), 1e-3)
        self.assertEqual(history, sorted(history, reverse=True))

    def test_momentum_accumulates_speed_over_several_steps(self):
        # the first step is identical: heavy ball needs history to matter
        plain = SGD(learning_rate=0.1)
        heavy = Momentum(learning_rate=0.1, momentum=0.9)
        plain_parameters = {"x": np.array([1.0])}
        heavy_parameters = {"x": np.array([1.0])}
        gradients = {"x": np.array([1.0])}
        for _ in range(3):
            plain_parameters = plain.update(plain_parameters, gradients)
            heavy_parameters = heavy.update(heavy_parameters, gradients)
        self.assertGreater(plain_parameters["x"].item(), heavy_parameters["x"].item())
        self.assertEqual(Momentum().momentum, 0.9)

    def test_rejects_bad_hyperparameters(self):
        with self.assertRaises(ValueError):
            SGD(learning_rate=0.0)
        with self.assertRaises(ValueError):
            SGD(learning_rate=0.1, momentum=1.0)

    def test_rejects_mismatched_keys_and_shapes(self):
        optimizer = SGD(learning_rate=0.1)
        with self.assertRaises(ValueError):
            optimizer.update({"w": np.zeros(2)}, {"b": np.zeros(2)})
        with self.assertRaises(ValueError):
            optimizer.update({"w": np.zeros(2)}, {"w": np.zeros(3)})


class TestRMSProp(unittest.TestCase):
    def test_first_step_is_dampened_by_the_square_root_of_the_gradient(self):
        optimizer = RMSProp(learning_rate=0.01, decay=0.9)
        parameters = {"x": np.array([0.0])}
        gradients = {"x": np.array([4.0])}
        updated = optimizer.update(parameters, gradients)
        # cache = 0.1 * 16 = 1.6, so the step is 0.01 * 4 / sqrt(1.6)
        expected = -0.01 * 4.0 / np.sqrt(1.6)
        self.assertAlmostEqual(updated["x"].item(), expected, places=8)


class TestAdam(unittest.TestCase):
    def test_bias_correction_makes_the_first_step_about_the_learning_rate(self):
        optimizer = Adam(learning_rate=0.01)
        parameters = {"x": np.array([0.0])}
        gradients = {"x": np.array([0.5])}
        updated = optimizer.update(parameters, gradients)
        self.assertAlmostEqual(updated["x"].item(), -0.01, places=6)

    def test_converges_on_a_quadratic(self):
        optimizer = Adam(learning_rate=0.1)
        parameters = {"x": np.array([1.0])}
        for _ in range(200):
            parameters = optimizer.update(parameters, {"x": 2.0 * parameters["x"]})
        self.assertLess(abs(parameters["x"].item()), 1e-2)

    def test_rejects_bad_hyperparameters(self):
        with self.assertRaises(ValueError):
            Adam(learning_rate=0.1, beta1=1.0)
        with self.assertRaises(ValueError):
            RMSProp(learning_rate=0.1, epsilon=0.0)


class TestOptimizerContract(unittest.TestCase):
    def test_keeps_the_parameter_dictionary_shape(self):
        parameters = {"w": np.zeros((2, 3)), "b": np.zeros(3)}
        gradients = {"w": np.ones((2, 3)), "b": np.ones(3)}
        updated = Adam(learning_rate=0.01).update(parameters, gradients)
        self.assertEqual(set(updated), set(parameters))
        self.assertEqual(updated["w"].shape, (2, 3))


if __name__ == "__main__":
    unittest.main()
