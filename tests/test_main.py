import io
import sys
import unittest
from contextlib import redirect_stdout
from unittest import mock

from src.main import build_xor_dataset, main, run_demo


class TestXorDataset(unittest.TestCase):
    def test_shape_and_values(self):
        inputs, targets = build_xor_dataset()
        self.assertEqual(inputs.shape, (4, 2))
        self.assertEqual(targets.shape, (4, 1))
        self.assertEqual(
            [float(value) for value in targets.ravel()], [0.0, 1.0, 1.0, 0.0]
        )


class TestRunDemo(unittest.TestCase):
    def test_reports_a_solved_xor(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            exit_code = run_demo(epochs=3000, seed=0)
        output = buffer.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("final loss:", output)
        self.assertIn("correct: 4/4", output)
        self.assertIn("xor solved", output)

    def test_says_so_when_it_did_not_learn(self):
        # a single epoch cannot separate the four points, and saying otherwise
        # would be the kind of README lie this repo is trying to avoid
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            exit_code = run_demo(epochs=1, seed=0)
        self.assertEqual(exit_code, 1)
        self.assertIn("xor not solved", buffer.getvalue())

    def test_verbose_prints_the_epoch_progress(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            run_demo(epochs=100, seed=0, verbose=True)
        self.assertIn("epoch", buffer.getvalue())


class TestCommandLine(unittest.TestCase):
    def test_main_returns_zero_with_default_arguments(self):
        buffer = io.StringIO()
        with mock.patch.object(sys, "argv", ["neural-net", "--epochs", "3000"]):
            with redirect_stdout(buffer):
                exit_code = main()
        self.assertEqual(exit_code, 0)
        self.assertIn("xor solved", buffer.getvalue())

    def test_rejects_a_negative_epoch_count(self):
        with mock.patch.object(sys, "argv", ["neural-net", "--epochs", "-5"]):
            with self.assertRaises(ValueError):
                with redirect_stdout(io.StringIO()):
                    main()


if __name__ == "__main__":
    unittest.main()
