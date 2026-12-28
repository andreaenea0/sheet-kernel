"""Validated entry point for geometry-only repair of centered 3x3/5x5 chart gaps."""
import argparse
from pathlib import Path
import numpy as np
from geometry_kernel import predict

def repair(grid):
    g=np.asarray(grid)
    if g.shape!=(13,13,3) or g.dtype!=np.float32 or not np.isfinite(g).all():
        raise ValueError('expected finite float32 XYZ, shape (13,13,3)')
    m=np.all(g==-1,axis=-1)
    y,x=np.mgrid[-6:7,-6:7]
    if not any(np.array_equal(m,np.maximum(abs(y),abs(x))<=s//2) for s in (3,5)) or np.any(g[~m]<0):
        raise ValueError('expected exactly centered 3x3 or 5x5 holes, all missing coordinates -1')
    v=predict(g)
    if not np.isfinite(v).all() or not np.array_equal(v[~m],g[~m]):raise RuntimeError('invalid output or modified visible points')
    return v

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    v=repair(np.load(a.input,allow_pickle=False))
    with a.output.open('xb') as f:np.save(f,v,allow_pickle=False)
if __name__=='__main__':main()
