"""Empirical Bayes interpolation using only the observed XYZ chart."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=2)
def _basis(mask):
    missing = np.frombuffer(mask, dtype=bool)
    y, x = np.indices((13, 13)).reshape(2, -1) - 6.
    h = np.column_stack((np.ones(x.size), x, y))
    dx, dy = [v[:, None] - v[None, :] for v in (x, y)]

    def gaussian(a, b):
        return np.exp(-.5 * ((dx / a)**2 + (dy / b)**2))

    # Smooth bending, short fluctuations and axis-aligned streaks.
    cov = [np.eye(x.size), gaussian(.7, .7), gaussian(1.5, 1.5),
           gaussian(3., 3.), gaussian(6., 6.)]
    for a, b in ((.35, 4), (.85, 6), (1.7, 7), (.75, 2)):
        cov += [gaussian(a, b), gaussian(b, a)]
    # Compressed charts can alternate between adjacent columns.
    cov += [np.cos(np.pi * dx) * gaussian(a, b) for a, b in ((3, 2), (6, 6))]
    cov = np.stack(cov)
    cov /= (2.01 - cov[:, 0, 1] - cov[:, 0, 13])[:, None, None]
    known = cov[:, ~missing]
    return (known[:, :, ~missing].reshape(len(cov), -1),
            known[:, :, missing].reshape(len(cov), -1),
            h[~missing], h[missing])


def predict(grid, steps=8):
    result = np.array(grid, dtype=np.float32, copy=True)
    mask = result[..., 0] == -1.
    if not mask.any():
        return result
    basis, cross, h, hh = _basis(mask.tobytes())
    xyz = grid[~mask].astype(float)
    n = len(xyz)
    weights = np.ones(len(basis))
    for k in range(steps + 1):
        cov = (weights @ basis).reshape(n, n)
        cov.flat[::n+1] += 1.e-6
        inv = np.linalg.inv(cov)
        # Integrate out the arbitrary affine map in chart coordinates.
        ih = inv @ h
        ihat = np.linalg.solve(h.T @ ih, ih.T)
        proj = inv - ih @ ihat
        alpha = proj @ xyz
        if k == steps:
            break
        # Multiplicative variance-component update, pooling XYZ.
        fit = basis @ (alpha @ alpha.T).ravel()
        cost = basis @ proj.ravel()
        weights *= np.sqrt(np.maximum(fit / cost, 1.e-8))
        weights /= weights.mean()
    result[mask] = hh @ (ihat @ xyz) + (weights @ cross).reshape(n, -1).T @ alpha
    return result
