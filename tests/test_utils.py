import unittest

import numpy as np

from src.utils import mean_squared_error, one_hot, to_numpy


class TestToNumpy(unittest.TestCase):
    def test_converts_nested_lists_to_float_array(self):
        result = to_numpy([[1, 2], [3, 4]])
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_array_equal(result, np.array([[1.0, 2.0], [3.0, 4.0]]))

    def test_returns_a_copy_of_the_values(self):
        values = np.array([1.0, 2.0])
        result = to_numpy(values)
        result[0] = 99.0
        self.assertEqual(values[0], 1.0)

    def test_rejects_text(self):
        with self.assertRaises(TypeError):
            to_numpy("12,34")

    def test_rejects_ragged_input(self):
        with self.assertRaises(ValueError):
            to_numpy([[1.0, 2.0], [3.0]])


class TestOneHot(unittest.TestCase):
    def test_encodes_integer_labels(self):
        encoded = one_hot([0, 2, 1])
        np.testing.assert_array_equal(
            encoded, np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        )

    def test_infers_or_accepts_the_number_of_classes(self):
        self.assertEqual(one_hot([0, 1]).shape, (2, 2))
        self.assertEqual(one_hot([0, 1], num_classes=4).shape, (2, 4))

    def test_rejects_negative_labels(self):
        with self.assertRaises(ValueError):
            one_hot([0, -1])

    def test_rejects_non_integer_labels(self):
        with self.assertRaises(ValueError):
            one_hot([0.0, 1.5])

    def test_rejects_labels_above_the_class_count(self):
        with self.assertRaises(ValueError):
            one_hot([0, 3], num_classes=3)

    def test_rejects_multi_dimensional_labels(self):
        with self.assertRaises(ValueError):
            one_hot([[0, 1]])


class TestMeanSquaredError(unittest.TestCase):
    def test_known_value(self):
        predictions = np.array([[1.0], [0.0]])
        targets = np.array([[0.5], [0.5]])
        self.assertAlmostEqual(mean_squared_error(predictions, targets), 0.25)

    def test_zero_for_identical_arrays(self):
        values = np.array([0.1, 0.2, 0.3])
        self.assertEqual(mean_squared_error(values, values), 0.0)

    def test_rejects_shape_mismatch(self):
        with self.assertRaises(ValueError):
            mean_squared_error(np.zeros((2, 1)), np.zeros((2, 2)))


if __name__ == "__main__":
    unittest.main()
