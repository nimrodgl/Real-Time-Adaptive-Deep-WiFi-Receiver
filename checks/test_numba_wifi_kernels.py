"""Offline equivalence checks for the Numba receiver kernels; never starts RF."""
import argparse
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
args, remaining = parser.parse_known_args()
runtime = ROOT / 'receiver_phase_tracker_live_20261203/receiver_python_cnn_matched_20261130'
sys.path.insert(0, str(runtime))
from cnn_live import native, numba_kernels as kernels


class NumbaKernelsTest(unittest.TestCase):
    def test_default_backend_never_loads_dll(self):
        self.assertEqual(native.BACKEND, 'numba')
        self.assertIsNone(native.LIB)
        from cnn_live import compact_native
        with patch('ctypes.CDLL', side_effect=AssertionError('DLL load attempted')):
            compact_native.load()
            for width in [2, 4]:
                pre = compact_native.prepare(np.ones((3, 64)), 1., np.ones((width, 3)))
                self.assertEqual(pre.shape, (3, 64, width))
                compact_native.transform(pre, np.zeros(width), np.ones((width, 3)), False, True)

    def test_viterbi_reference_random_ties_and_termination(self):
        from python_rx.phy import viterbi_reference
        rng = np.random.default_rng(71)
        for observations in [np.zeros((64, 2)), rng.normal(size=(2048, 2)),
                             rng.integers(-1, 2, (1024, 2)).astype(float)]:
            for terminated in [False, True]:
                expected, metric = viterbi_reference(observations, soft=True, terminated=terminated)
                actual, actual_metric = kernels.viterbi(observations, soft=True, terminated=terminated)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(actual_metric, metric)

    def test_viterbi_encoded_round_trip(self):
        from python_rx.phy import encode
        rng = np.random.default_rng(93)
        for terminated in [False, True]:
            bits = rng.integers(0, 2, 512, dtype=np.uint8)
            if terminated:
                bits[-6:] = 0
            soft = 2. * encode(bits).astype(float) - 1.
            decoded, _ = kernels.viterbi(soft, soft=True, terminated=terminated)
            np.testing.assert_array_equal(bits, decoded)

    def test_cnn_scalar_reference_all_modes_and_widths(self):
        rng = np.random.default_rng(41)
        for width in [2, 4]:
            iq = rng.normal(size=(3, 64)) + 1j * rng.normal(size=(3, 64))
            w1 = rng.normal(size=(width, 3)) + 1j * rng.normal(size=(width, 3))
            w2 = rng.normal(size=(width, 3)) + 1j * rng.normal(size=(width, 3))
            expected = np.empty((3, 64, width), complex)
            for k in range(3):
                for n in range(64):
                    for h in range(width):
                        expected[k, n, h] = sum(iq[k, (n-q) % 64] / 1.3 * w1[h, q] for q in range(3))
            np.testing.assert_allclose(kernels.prepare(iq, 1.3, w1), expected, rtol=1e-13, atol=1e-13)
            expected[0, 0] = 0.  # Zero-amplitude activation and derivative boundary.
            thresholds = np.arange(width) - 1.
            for derivative in [False, True]:
                amp = np.abs(expected)
                act = (amp + thresholds > 0) if derivative else np.maximum(amp + thresholds, 0.)
                hidden = expected / np.maximum(amp, 1e-12) * act
                shifted = np.stack([np.roll(hidden, q, axis=1) for q in range(3)], axis=-1)
                for expanded in [False, True]:
                    reference = shifted if expanded else np.sum(shifted * w2, axis=-1)
                    actual = kernels.time_features(expected, thresholds, w2, derivative, expanded)
                    np.testing.assert_allclose(actual, reference, rtol=1e-13, atol=1e-13)
            # Unbatched and noncontiguous inputs preserve the public shape contract.
            np.testing.assert_allclose(kernels.prepare(iq[0, ::-1], 1.3, w1),
                                       kernels.prepare(iq[:, ::-1], 1.3, w1)[0])

    def test_validation(self):
        for value in [[], [np.nan, 0], [np.inf, 0]]:
            with self.assertRaises(ValueError):
                kernels.viterbi(value, soft=True)
        with self.assertRaises(ValueError):
            kernels.viterbi([1, 1])
        with self.assertRaises(ValueError):
            kernels.prepare(np.ones(64), 0., np.ones((4, 3)))
        with self.assertRaises(ValueError):
            kernels.time_features(np.ones((4, 64, 4)), np.zeros(4), np.ones((4, 3)), False, False)


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0], *remaining], verbosity=2)
