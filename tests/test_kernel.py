import itertools
import math
import sys
import unittest

from alignlab.kernel import align


def enumerate_paths(logits, labels):
    probabilities = []
    for row in logits:
        maximum = max(row)
        weights = [math.exp(value - maximum) for value in row]
        probabilities.append([value / math.fsum(weights) for value in weights])

    vocab = len(logits[0])
    matching = []
    for path in itertools.product(range(vocab), repeat=len(logits)):
        collapsed = tuple(symbol for symbol, _ in itertools.groupby(path) if symbol)
        if collapsed == labels:
            weight = math.prod(probabilities[t][symbol] for t, symbol in enumerate(path))
            matching.append((path, weight))

    mass = math.fsum(weight for _, weight in matching)
    posterior = tuple(
        tuple(
            math.fsum(weight for path, weight in matching if path[t] == symbol) / mass
            for symbol in range(vocab)
        )
        for t in range(len(logits))
    )
    return -math.log(mass), posterior


class KernelTests(unittest.TestCase):
    def assert_matrix_close(self, actual, expected, places=12):
        self.assertEqual(len(actual), len(expected))
        for actual_row, expected_row in zip(actual, expected):
            self.assertEqual(len(actual_row), len(expected_row))
            for actual_value, expected_value in zip(actual_row, expected_row):
                self.assertAlmostEqual(actual_value, expected_value, places=places)

    def test_loss_and_posterior_match_collapsed_path_enumeration(self):
        logits = (
            (0.2, 1.1, -0.7),
            (1.4, -0.2, 0.7),
            (0.2, 1.2, -1.3),
            (-0.9, 1.6, 0.4),
        )
        for labels in ((), (1,), (1, 2), (1, 1), (2, 1, 1)):
            with self.subTest(labels=labels):
                expected_loss, expected_posterior = enumerate_paths(logits, labels)
                result = align(logits, labels)
                self.assertTrue(result.feasible)
                self.assertAlmostEqual(result.loss, expected_loss, places=12)
                self.assert_matrix_close(result.posterior, expected_posterior)

    def test_gradient_matches_centered_finite_differences(self):
        logits = [[1.3, -0.3, 0.8], [-0.7, 1.0, 0.4], [0.2, 0.1, 1.1]]
        labels = (1, 2)
        step = 1e-5
        result = align(logits, labels)
        for t, row in enumerate(logits):
            self.assertAlmostEqual(math.fsum(result.gradient[t]), 0.0, places=12)
            for symbol, original in enumerate(row):
                row[symbol] = original + step
                plus = align(logits, labels).loss
                row[symbol] = original - step
                minus = align(logits, labels).loss
                row[symbol] = original
                numeric = (plus - minus) / (2 * step)
                self.assertAlmostEqual(result.gradient[t][symbol], numeric, places=8)

    def test_rowwise_logit_offsets_preserve_result(self):
        logits = ((0.5, 1.25, -1.5), (1.5, -0.5, 0.25), (-0.25, 1.5, 1.75))
        offsets = (10_000, -20_000, 50_000)
        shifted = tuple(tuple(value + offset for value in row) for row, offset in zip(logits, offsets))
        expected = align(logits, (1, 1))
        result = align(shifted, (1, 1))
        self.assertAlmostEqual(result.loss, expected.loss, places=12)
        self.assert_matrix_close(result.posterior, expected.posterior)
        self.assert_matrix_close(result.gradient, expected.gradient)

    def test_absent_symbol_has_zero_posterior_but_positive_gradient(self):
        result = align(((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), (1,))
        self.assertEqual(tuple(row[2] for row in result.posterior), (0.0, 0.0))
        for row in result.gradient:
            self.assertAlmostEqual(row[2], 1 / 3)

    def test_infeasible_alignment_returns_zero_matrices(self):
        for labels in ((1, 1), (1, 2, 1)):
            with self.subTest(labels=labels):
                result = align(((0, 0, 0), (0, 0, 0)), labels)
                self.assertFalse(result.feasible)
                self.assertEqual(result.loss, math.inf)
                self.assertEqual(result.gradient, ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
                self.assertEqual(result.gradient, result.posterior)

    def test_zero_frames_require_vocab_and_can_align_an_empty_target(self):
        with self.assertRaises(ValueError):
            align((), ())
        empty = align((), (), vocab=1)
        self.assertTrue(empty.feasible)
        self.assertEqual((empty.loss, empty.gradient, empty.posterior), (0.0, (), ()))
        impossible = align((), (1,), vocab=2)
        self.assertFalse(impossible.feasible)
        self.assertEqual((impossible.loss, impossible.gradient, impossible.posterior), (math.inf, (), ()))

    def test_large_finite_logits_keep_feasible_posteriors(self):
        limit = sys.float_info.max
        result = align(((limit, -limit),), (1,))
        self.assertTrue(result.feasible)
        self.assertEqual(result.loss, math.inf)
        self.assertEqual(result.posterior, ((0.0, 1.0),))
        self.assertEqual(result.gradient, ((1.0, -1.0),))

    def test_extremely_rare_paths_preserve_relative_path_counts(self):
        result = align(((1e308, -1e308),) * 3, (1,))
        self.assertTrue(result.feasible)
        self.assert_matrix_close(result.posterior, ((2 / 3, 1 / 3),) * 3)
        self.assert_matrix_close(result.gradient, ((1 / 3, -1 / 3),) * 3)

    def test_confident_blank_preserves_tiny_positive_loss(self):
        result = align(((0.0, -50.0),), ())
        self.assertTrue(result.feasible)
        expected = math.log1p(math.exp(-50.0))
        self.assertTrue(math.isclose(result.loss, expected, rel_tol=1e-14))

    def test_low_path_probability_is_calculated_in_log_space(self):
        logits = ((1_200.0, 0.0),) * 3
        result = align(logits, (1, 1))
        self.assertTrue(result.feasible)
        self.assertAlmostEqual(result.loss, 2_400.0)
        self.assertEqual(result.posterior, ((0.0, 1.0), (1.0, 0.0), (0.0, 1.0)))

    def test_invalid_shapes_values_and_labels_are_rejected(self):
        cases = (
            (((0.0, 1.0), (0.0,)), (), None),
            (((),), (), None),
            (((0.0, 1.0),), (), 3),
            (((0.0, math.inf),), (), None),
            (((0.0, math.nan),), (), None),
            (((0.0, 1.0),), (0,), None),
            (((0.0, 1.0),), (2,), None),
            (((0.0, 1.0),), (-1,), None),
            (((0.0, 1.0),), (1.0,), None),
            (((0.0, 1.0),), (True,), None),
            ((), (), 0),
            ((), (), True),
        )
        for logits, labels, vocab in cases:
            with self.subTest(logits=logits, labels=labels, vocab=vocab):
                with self.assertRaises(ValueError):
                    align(logits, labels, vocab=vocab)


if __name__ == "__main__":
    unittest.main()
