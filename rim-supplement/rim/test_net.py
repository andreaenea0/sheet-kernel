"""Numerical tests for dense inference without the training framework."""

import unittest

import numpy as np

if __package__:
    from .net import decode
else:
    from net import decode


def _parameters():
    rng = np.random.default_rng(42)
    weights = {}

    def add(name, inputs, outputs, side):
        shape = (outputs, inputs, side, side)
        scale = 1 / np.sqrt(inputs * side * side)
        weights[name + ".weight"] = rng.normal(0, scale, shape).astype("f")
        weights[name + ".bias"] = rng.normal(0, 0.1, outputs).astype("f")

    add("stem", 20, 32, 1)
    for i in range(4):
        add(f"units.{i}.0", 32, 32, 3)
        add(f"units.{i}.2", 32, 32, 3)
    add("end.1", 32, 3, 1)
    return weights


def _reference(features, weights):
    """Sum spatial offsets separately in double precision, including edges."""
    def conv(x, name):
        w = weights[name + ".weight"].astype(float)
        side = w.shape[-1]
        radius = side // 2
        a = np.pad(x, ((0, 0), (radius, radius), (radius, radius), (0, 0)))
        y = np.zeros(x.shape[:-1] + (len(w),))
        y += weights[name + ".bias"]
        for i in range(side):
            for j in range(side):
                v = a[:, i:i+11, j:j+11]
                y += np.einsum("bhwc,oc->bhwo", v, w[:, :, i, j])
        return y

    def silu(x):
        return x / (1 + np.exp(-x))

    f = conv(features.astype(float), "stem")
    for i in range(4):
        h = silu(conv(f, f"units.{i}.0"))
        f += conv(h, f"units.{i}.2") / 2
    return conv(silu(f), "end.1")


class DenseInferenceTest(unittest.TestCase):
    def test_dense_values_and_chunk_boundary(self):
        params = _parameters()
        x = np.random.default_rng(28).standard_normal((9, 11, 11, 20)).astype("f")
        x = x[:, :, ::-1]  # Noncontiguous inputs also occur under reflection.
        for arr in (x, *params.values()):
            arr.flags.writeable = False
        expected = _reference(x, params)
        for n in (0, 1, 3, 5, 9):
            with self.subTest(n=n):
                actual = decode(x[:n], params)
                self.assertEqual(actual.shape, (n, 11, 11, 3))
                self.assertEqual(actual.dtype, np.float32)
                np.testing.assert_allclose(actual, expected[:n], atol=2e-6, rtol=2e-6)

    def test_shapes(self):
        params = _parameters()
        with self.assertRaises(ValueError):
            decode(np.zeros((1, 20, 11, 11), "f"), params)
        params["units.2.0.weight"] = np.zeros((32, 32, 1, 9), "f")
        with self.assertRaisesRegex(ValueError, "units.2.0"):
            decode(np.zeros((1, 11, 11, 20), "f"), params)


if __name__ == "__main__":
    unittest.main()
