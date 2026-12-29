"""Local geometric prediction from the visible rim only. No tomographic samples."""
from functools import lru_cache
import numpy as np
from scipy import linalg
from pathlib import Path
import hashlib
from .net import decode

FINGERPRINT='3a5d0f5cf0d76a4cc027fdd37b733f796ec16704598889581123af9b2ed97a55'
WEIGHTS=Path(__file__).with_name('rim.npz')
COORD=np.stack(np.meshgrid(np.arange(-6,7),np.arange(-6,7)),axis=2).astype(float)
R=np.max(np.abs(COORD),axis=-1)
@lru_cache(maxsize=1)
def _load():
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()!=FINGERPRINT:
        raise ValueError('Unexpected parameter file')
    with np.load(WEIGHTS,allow_pickle=False) as t:return dict(t)

@lru_cache(maxsize=128)
def kernel(code):
    h=np.frombuffer(code,dtype=bool).reshape(13,13)
    if not h.any() or (h & (R>2.)).any():raise ValueError('Hole outside the five central rows and columns')
    g=np.arange(169).reshape(13,13)[1:-1,1:-1].ravel()
    op=np.zeros((len(g),169))
    for k in (-13,-1,1,13):op[np.arange(len(g)),g+k]=-1.
    op[np.arange(len(g)),g]=4.
    inside=op[:,h.ravel()]
    prop=linalg.solve(inside.T@inside,-inside.T@op[:,~h.ravel()],assume_a='pos')
    u=COORD[~h].T
    mean=u.mean(1)
    u=u-mean[:,None]
    moment=u@u.T
    weights=linalg.solve(moment,u,assume_a='pos')
    if not np.any(mean) and moment[0,1]==0.:
        weights=u/np.sum(u*u,axis=1,keepdims=True)
    return h,prop,weights,COORD-mean

def unit(x):
    length=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.min(length)<1.e-6:raise ValueError('singular chart')
    return x/length

def feature(g,mask):
    hole,prop,average,uv=kernel(mask.tobytes())
    observed=g[:,~hole].astype(float)
    if not np.isfinite(observed).all() or np.min(observed)<0.:raise ValueError('corrupt')
    slopes=average@observed
    e1=unit(slopes[:,0])
    n=unit(np.cross(e1,slopes[:,1]))
    basis=np.stack([e1,np.cross(n,e1),n],1)
    restored=np.empty_like(g,dtype=np.float64)
    restored[:,~hole]=observed
    restored[:,hole]=prop@observed
    residual=restored.reshape(len(g),169,3)-observed.mean(1)[:,None]-uv.reshape(169,2)@slopes
    q=(residual@basis.transpose(0,2,1)).reshape(g.shape)
    m=q[:,1:-1,1:-1]
    l,r=q[:,1:-1,:-2],q[:,1:-1,2:]
    t,b=q[:,:-2,1:-1],q[:,2:,1:-1]
    cross=.25*(q[:,2:,2:]+q[:,:-2,:-2]-q[:,2:,:-2]-q[:,:-2,2:])
    xx,yy=r+l-2.*m,t+b-2.*m
    scale=(.04**2+np.mean(xx**2+yy**2+2.*cross**2,axis=(1,2,3)))**.5
    scale=np.clip(scale,.05,.6)
    u=scale[:,None,None,None]
    info=np.broadcast_to(hole[None,1:-1,1:-1,None],m.shape[:-1]+(1,))
    f=np.concatenate([m*.2/u,.25*(r-l)/u,.25*(b-t)/u,xx/u,yy/u,cross/u,info,
                      np.zeros_like(info,dtype=float)+u],-1)
    return np.clip(f,-8.,8.).astype('f'),restored,basis,scale

def sym(g,i,undo=False):
    if i<0 or i>7:raise ValueError('sym')
    if undo:g=np.rot90(g,-(i%4),axes=(1,2))
    if i>=4:g=g[:,:,::-1]
    if not undo:g=np.rot90(g,i%4,axes=(1,2))
    return g.copy()

def _apply(x,m,weights):
    items=[]
    for i in range(8):
        mask=sym(m[None],i)[0]
        features,xyz,b,s=feature(sym(x,i),mask)
        y=decode(features,weights)[:,mask[1:-1,1:-1]]
        xyz[:,mask]+=(y*s[:,None,None])@b
        items.append(sym(xyz,i,True))
    return np.mean(items,axis=0).astype('f')

def repair_windows(xyz,missing):
    """Repair masked vertices of float32 [N,13,13,3] XYZ windows at pitch 2.

    Each Boolean mask must lie within rows and columns 4..8 (zero based).
    Outside vertices are copied bitwise, never updated. Negative values or
    NaNs in masked cells are ignored. Raises ValueError on unsupported rims.
    """
    x,m=np.asarray(xyz),np.asarray(missing)
    if (x.ndim!=4 or x.shape[1:]!=(13,13,3) or x.dtype!=np.float32 or m.dtype!=bool
         or m.shape!=x.shape[:3]):raise ValueError('Need N×13×13×3 float32 XYZ, N×13×13 bool mask')
    if (m & (R>2.)).any() or not np.isfinite(x[~m]).all() or (x[~m]<0.).any():
        raise ValueError('Invalid visible rim or hole out of range')
    groups={}
    for i,h in enumerate(m):
        if h.any():groups.setdefault(h.tobytes(),[]).append(i)
    out=x.copy()
    for ids in groups.values():
        h=m[ids[0]]
        for k in range(0,len(ids),32):
            rows=ids[k:k+32]
            a=x[rows].copy()
            a[:,h]=-1.
            for axis in (0,1):
                u=~(np.take(h,range(1,13),axis)|np.take(h,range(12),axis))
                norm=np.linalg.norm(np.diff(a.astype(float),axis=axis+1)[:,u],axis=-1)
                pitch=np.median(norm,axis=1)
                if ((pitch<1.4)|(pitch>2.8)).any():raise ValueError('Expected ~2 native voxels between grid neighbors')
            r=_apply(a,h,_load())
            if not np.isfinite(r[:,h]).all() or (r[:,h]<0).any():
                raise ValueError('Unusable prediction')
            z=out[rows]
            z[:,h]=r[:,h]
            out[rows]=z
    return out
