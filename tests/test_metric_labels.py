"""Regression tests for invalid evaluation labels."""

import unittest

import numpy as np

from eval.metrics import binary_auroc, brier_score, expected_calibration_error


class TestMetricLabels(unittest.TestCase):
    def test_reject_binary_fractions_before_cast(self):
        for metric in (binary_auroc, brier_score, expected_calibration_error):
            for label in (-0.2, 0.9, 1.1, np.inf, np.nan):
                with self.subTest(metric=metric.__name__, label=label):
                    with self.assertRaises(ValueError):
                        metric(np.array([0.1, 0.9]), np.array([label, 1]))

    def test_reject_invalid_class_indices(self):
        for metric in (brier_score, expected_calibration_error):
            for label in (-1, 0.5, 2, np.nan, np.inf, "-1"):
                with self.subTest(metric=metric.__name__, label=label):
                    with self.assertRaises(ValueError):
                        metric(np.array([[0.0, 1.0]]), np.array([label]))

    def test_valid_inputs_keep_their_scores(self):
        for metric in (brier_score, expected_calibration_error):
            for labels in ([0, 1], [0.0, 1.0], ["0", "1"], [False, True]):
                self.assertEqual(metric(np.eye(2), np.array(labels)), 0.0)
            self.assertEqual(metric(np.array([0.0, 1.0]), np.array(["no", "yes"])), 0.0)
        self.assertEqual(binary_auroc(np.array([0.1, 0.9]), np.array([False, True])), 1.0)
