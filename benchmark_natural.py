"""Natural-hole shapes from public PHerc0191; paired artificial masks on two prospective geometry cohorts.

Run against the published SheetKernel checkout and exact six archives in roster.json.
Selection is geometry-only, frozen from fixed stratified source scan before any scores.
Public source geometry CC BY-NC 4.0: obtain separately, no redistribution.
"""
import argparse, csv, hashlib, io, json, pathlib, sys, time, zipfile
import numpy as np
from PIL import Image
from scipy.ndimage import label

SELECTED = [
 ('PHerc0191_z00000_s2_00026',3,7,26,20,'070519d82300b0b0cb42cb43f8b36a59c9519c1d84ded993a1aedf48c7325477'),
 ('PHerc0191_z03072_s2_00164',5,17,25,22,'bd596490448c8a297a8d4c17e3d764b4e3795a9445eeeb5b7f0689b49380b1fc'),
 ('PHerc0191_z03072_s4_00096',4,4,20,14,'e5ecc2d766c49f4a929bcc23b313633686d17a91878f06a997370c2594b82623')]
LIMIT={'PHerc0191':12652,'PHerc0268':9889,'PHerc0211':12944}
SOURCE_COMMIT='93036c481917a89126a133702c5a3ee1c3c28e2b'

def sha(x): return hashlib.sha256(x).hexdigest()
def load(z,n,t): return np.asarray(Image.open(io.BytesIO(z.read(f'{n}/{t}.tif'))))

def diagnostics(v,m):
    yy,xx=np.meshgrid(np.arange(13),np.arange(13),indexing='ij')
    a=np.column_stack([np.ones(13*13),xx.ravel(),yy.ravel()]);t=np.linalg.lstsq(a[~m.ravel()],v[~m],rcond=None)[0]
    normal=np.cross(t[1],t[2]);normal/=np.linalg.norm(normal)
    edge_seen=[];edge_new=[]
    for ax in (0,1):
        d=np.linalg.norm(np.diff(v.astype(float),axis=ax),axis=-1)
        M=(m[:-1]|m[1:]) if ax==0 else (m[:,:-1]|m[:,1:]); edge_new.extend(d[M]);edge_seen.extend(d[~M])
    tri_seen=[];tri_new=[]
    for v0,v1,v2,m0,m1,m2 in [(v[:-1,:-1],v[:-1,1:],v[1:,:-1],m[:-1,:-1],m[:-1,1:],m[1:,:-1]),(v[1:,1:],v[1:,:-1],v[:-1,1:],m[1:,1:],m[1:,:-1],m[:-1,1:])]:
        q=np.cross(v1.astype(float)-v0,v2.astype(float)-v0)@normal; M=m0|m1|m2;tri_new.extend(q[M]);tri_seen.extend(q[~M])
    return dict(observed_edge_median=float(np.median(edge_seen)),new_edge_min=float(np.min(edge_new)),new_edge_max=float(np.max(edge_new)),new_edge_max_over_median=float(np.max(edge_new)/np.median(edge_seen)),observed_tri_nonpositive=int(np.sum(np.array(tri_seen)<=0)),new_tri_nonpositive=int(np.sum(np.array(tri_new)<=0)),new_triangles=len(tri_new))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkout',type=pathlib.Path);p.add_argument('archives',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path);a=p.parse_args()
    sys.path.insert(0,str(a.checkout));from geometry_kernel import predict;from reference_plate import interpolate
    from repair_enclosed import repair_enclosed
    roster=json.loads((a.checkout/'roster.json').read_text());Z={}
    for sc,info in roster.items():
        for ss in info['source']:
            f=a.archives/f'{sc}_s{ss["s"]}.zip'
            with f.open('rb') as r:assert hashlib.file_digest(r,'sha256').hexdigest()==ss['sha256'],f
            Z[sc,ss['s']]=zipfile.ZipFile(f)
    M=[];natural=[]
    for n,i,y,x,k,h in SELECTED:
        z=Z['PHerc0191',int(n.split('_s')[1][0])];lab,_=label(load(z,n,'x')==-1);m=lab[y:y+13,x:x+13]==i
        assert m.sum()==k and sha(m.tobytes())==h and label(m)[1]==1
        assert (lab[y:y+13,x:x+13]!=0).sum()==k, 'no additional holes'
        g=np.stack([load(z,n,t)[y:y+13,x:x+13] for t in 'xyz'],-1).astype('f')
        assert np.all(g[m]==-1) and np.isfinite(g[~m]).all() and (g[~m]>=0).all() and g[~m,2].max()<LIMIT['PHerc0191']
        v=repair_enclosed(g);q=interpolate(g,m);assert np.array_equal(v.view(np.uint32),predict(g).view(np.uint32));M.append(m)
        natural.append(dict(name=n,component=i,origin_yx=[y,x],size=k,mask_sha=h,source_grid_sha=sha(g.tobytes()),output_sha=sha(v.tobytes()),max_observed_z=float(g[~m,2].max()),plate=diagnostics(q,m),kernel=diagnostics(v,m)))
    G=[];meta=[]
    for sc in ('PHerc0268','PHerc0211'):
        info=roster[sc]
        for i,r in enumerate(info['windows']):
            y,x=r['y'],r['x'];z=Z[sc,r['s']];g=np.stack([load(z,r['name'],t)[y:y+13,x:x+13] for t in 'xyz'],-1).astype('f')
            assert sha(g.tobytes())==r['grid_hash'] and g.shape==(13,13,3) and np.isfinite(g).all() and (g>=0).all() and g[...,2].max()<LIMIT[sc]
            # Independently reverify that the actual source boxes are separated by >=20 native voxels in at least one coordinate.
            flat=g.reshape(-1,3);lo=flat.min(0);hi=flat.max(0)
            for old_sc,_,_,_,old_lo,old_hi in meta:
                if old_sc==sc:assert np.max(np.maximum(lo-old_hi,old_lo-hi))>=20
            G.append(g);meta.append((sc,i,info['pitch'],r['grid_hash'],lo,hi))
    R=[];T={k:0. for k in ('plate','kernel')}
    for mid,m in enumerate(M):
        for gr,(sc,idx,pitch,grid_hash,*_) in zip(G,meta,strict=True):
            if idx%3!=mid:continue
            q=gr.copy();q[m]=-1;pred={}
            for n,fn in [('plate',lambda x:interpolate(x,m)),('kernel',repair_enclosed)]:
                t=time.perf_counter();v=fn(q);T[n]+=time.perf_counter()-t
                assert np.array_equal(v[~m].view(np.uint32),q[~m].view(np.uint32)) and np.isfinite(v).all();pred[n]=v[m]
            assert np.array_equal(pred['kernel'].view(np.uint32),predict(q)[m].view(np.uint32))
            e={k:np.linalg.norm((v.astype(float)-gr[m])*pitch,axis=1) for k,v in pred.items()}
            R.append(dict(scroll=sc,window=idx,grid_hash=grid_hash,mask=mid,n=int(m.sum()),pitch=pitch,methods={k:dict(sse=float(v@v),peak=float(v.max())) for k,v in e.items()}))
    def agg(r):
        return {n:dict(rmse=float(np.sqrt(sum(x['methods'][n]['sse'] for x in r)/sum(x['n'] for x in r))),peak=max(x['methods'][n]['peak'] for x in r),peak_gt_voxel=sum(x['methods'][n]['peak']>x['pitch'] for x in r),wins_vs_plate=sum(x['methods'][n]['sse']<x['methods']['plate']['sse'] for x in r)) for n in T}
    out=dict(source_commit=SOURCE_COMMIT,all=agg(R),families={s:agg([x for x in R if x['scroll']==s]) for s in ('PHerc0268','PHerc0211')},masks={m:agg([x for x in R if x['mask']==m]) for m in range(3)},seconds=T,actual_gaps=natural,num_hidden=sum(x['n'] for x in R),n=len(R),rows=R)
    if a.output:a.output.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2))

if __name__=='__main__':main()
