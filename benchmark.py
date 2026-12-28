"""Source-only reproducibility: download the six pinned public archives separately."""
import argparse, csv, hashlib, io, json, pathlib, time, zipfile
import numpy as np
import tifffile
from geometry_kernel import predict
from reference_plate import interpolate
HERE=pathlib.Path(__file__).parent
PIN='https://github.com/samvsnvsn/sheetvote/releases/download/patches-v1/'
ORIGINAL={'PHerc0191':('20250821151635',12652), 'PHerc0268':('20251110183117',9889), 'PHerc0211':('20250821151803',12944)}
def sha(x):return hashlib.sha256(x).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('archives',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
 roster=json.loads((HERE/'roster.json').read_text());recorded=json.loads((HERE/'receipts/results.json').read_text());res=[];cost={'plate':0.,'kernel':0.}
 for scroll,info in roster.items():
  grids=[]; sha_dict={s['s']:s['sha256'] for s in info['source']};zs={}
  for s in (2,4):
   f=a.archives/f'{scroll}_s{s}.zip';
   with open(f,'rb') as r:assert hashlib.file_digest(r,'sha256').hexdigest()==sha_dict[s],f
   zs[s]=zipfile.ZipFile(f)
  for row in info['windows']:
   z=zs[row['s']];name=row['name'];m=json.loads(z.read(name+'/meta.json'));assert m['uuid']==name and m['volume']==ORIGINAL[scroll][0] and m['scale']==[0.05,0.05]
   g=np.stack([tifffile.imread(io.BytesIO(z.read(name+'/'+t+'.tif'))) for t in 'xyz'],-1).astype('f')[row['y']:row['y']+13,row['x']:row['x']+13].copy()
   assert g.shape==(13,13,3) and np.isfinite(g).all() and (g>=0).all() and g[...,2].max()<ORIGINAL[scroll][1] and sha(g.tobytes())==row['grid_hash']
   grids.append(g)
  for z in zs.values():z.close()
  G=np.stack(grids)
  for size in (3,5):
   r,c=np.mgrid[-6:7,-6:7]; h=np.maximum(abs(r),abs(c))<=size//2;m=G.copy();m[:,h]=-1
   fixed={}
   for name,fn in [('plate',lambda v:interpolate(v,h)),('kernel',predict)]:
    start=time.perf_counter();v=np.stack([fn(q) for q in m]);cost[name]+=time.perf_counter()-start
    assert np.array_equal(v[:,~h],m[:,~h]) and np.isfinite(v).all();fixed[name]=v[:,h].copy()
   for i,x in enumerate(info['windows']):
    e={n:np.linalg.norm((v[i].astype(float)-G[i,h])*info['pitch'],axis=-1) for n,v in fixed.items()}
    res.append(dict(scroll=scroll,pitch=info['pitch'],chart=i,s=x['s'],size=size,methods={n:dict(sse=float(v@v),peak=float(v.max())) for n,v in e.items()}))
 assert len(res)==360 and len(recorded['rows'])==360
 # Explicit match on source, chart, hole size and all error metrics; allow only numerical roundoff below 1e-6 um2.
 key=lambda r:(r['scroll'],r['chart'],r['size']);maxdiff=0.
 for u,v in zip(sorted(res,key=key),sorted(recorded['rows'],key=key),strict=True):
  assert key(u)==key(v)
  for n in ('plate','kernel'):
   for stat in ('sse','peak'):
    diff=abs(u['methods'][n][stat]-v['methods'][n][stat]);maxdiff=max(maxdiff,diff);assert diff<1e-6,(key(u),n,stat,diff)
 def agg(rows):
  return {n:dict(rmse=float(np.sqrt(sum(x['methods'][n]['sse'] for x in rows)/sum(x['size']**2 for x in rows))),over=int(sum(x['methods'][n]['peak']>x['pitch'] for x in rows)),peak=float(max(x['methods'][n]['peak'] for x in rows)),wins=int(sum(x['methods'][n]['sse']<x['methods']['plate']['sse'] for x in rows))) for n in ('plate','kernel')}
 out=dict(all=agg(res),transfer=agg([r for r in res if r['scroll']!='PHerc0191']),families={s:agg([r for r in res if r['scroll']==s]) for s in roster},wall_seconds=cost,max_reproduction_err=maxdiff,rows=len(res))
 a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
