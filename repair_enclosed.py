"""Opt-in single connected enclosed 1..25 point gap repair for 13x13 TIFXYZ charts.

Uses unchanged SheetKernel geometry_kernel.predict from the MIT public commit
93036c481917a89126a133702c5a3ee1c3c28e2b (Andrea Galesso).
No CT, labels, learned weights, or changes to visible XYZ coordinates.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from geometry_kernel import predict


def repair_enclosed(grid):
    g = np.asarray(grid)
    if g.shape != (13, 13, 3) or g.dtype != np.float32 or not np.isfinite(g).all():
        raise ValueError('expected finite float32 XYZ, shape (13,13,3)')
    m = np.all(g == -1, axis=-1)
    if np.any(g[~m] < 0) or not 1 <= int(m.sum()) <= 25 or label(m)[1] != 1:
        raise ValueError('expected exactly one 4-connected hole with 1..25 missing vertices, all missing coordinates -1')
    if m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any():
        raise ValueError('need two intact outer rings')
    v = predict(g)
    if not np.isfinite(v).all() or np.any(v < 0) or not np.array_equal(v[~m].view(np.uint32), g[~m].view(np.uint32)):
        raise RuntimeError('invalid output or modified visible points')
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    v = repair_enclosed(np.load(a.input, allow_pickle=False))
    with a.output.open('xb') as f:
        np.save(f, v, allow_pickle=False)


if __name__ == '__main__':
    main()
