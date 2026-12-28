"""Exact geometry-only biharmonic reference (extracted from submitted dense.py)."""

from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


@lru_cache(maxsize=6)
def _plate(height, width, mask_bytes):
    """Factor two fixed-rim least squares problems. No coordinates enter the cache."""
    erase = np.frombuffer(mask_bytes, dtype=bool)
    ids = np.arange(height * width).reshape(height, width)
    centers = ids[1:-1, 1:-1].ravel()
    identity = sparse.eye(height * width, format="csr")
    lap = 4 * identity[centers] - sum(identity[centers + s] for s in (-width, -1, 1, width))
    movable = lap[:, erase]
    gram = (movable.T @ movable).tocsc()
    stiffness = 0.004
    plain = splu(gram)
    smooth = splu(gram + stiffness * sparse.eye(gram.shape[0], format="csc"))
    return plain, -movable.T @ lap, smooth, stiffness


def _validate(xyz, missing):
    a, m = np.asarray(xyz), np.asarray(missing)
    if (
        a.ndim != 3
        or a.shape[-1] != 3
        or a.dtype != np.float32
        or m.dtype != bool
        or m.shape != a.shape[:2]
    ):
        raise ValueError("Provide float32 XYZ and a Boolean missing mask on the same grid")
    if min(m.shape) < 5 or m.size > 65536 or not m.any() or m.sum() > 16384:
        raise ValueError("Expected a small patch and a nonempty gap")
    if m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any():
        raise ValueError("Need two intact rings around the missing vertices")
    if not np.isfinite(a[~m]).all() or (a[~m] < 0).any():
        raise ValueError("Invalid vertex outside the gap")
    return a, m


def interpolate(xyz, missing):
    """Biharmonic reference solution, with each supplied coordinate held fixed."""
    a, m = _validate(xyz, missing)
    out = a.astype(np.float64)
    out[m] = 0.0
    solver, rhs, _, _ = _plate(*m.shape, m.tobytes())
    out[m] = solver.solve(rhs @ out.reshape(-1, 3))
    return out.astype(np.float32)

