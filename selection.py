"""Reproduce geometry-only first qualifying natural components in a fixed source scan."""
import argparse,hashlib,io,json,pathlib,zipfile
import numpy as np
from PIL import Image
from scipy.ndimage import label,find_objects

def main():
 p=argparse.ArgumentParser();p.add_argument('checkout',type=pathlib.Path);p.add_argument('archives',type=pathlib.Path);a=p.parse_args()
 roster=json.loads((a.checkout/'roster.json').read_text());exclude={r['name'] for r in roster['PHerc0191']['windows']};seen=set();out=[];checked=0
 for s in (2,4):
  f=a.archives/f'PHerc0191_s{s}.zip'
  with f.open('rb') as r:assert hashlib.file_digest(r,'sha256').hexdigest()==next(v['sha256'] for v in roster['PHerc0191']['source'] if v['s']==s)
  z=zipfile.ZipFile(f);names=[n for n in z.namelist() if n.endswith('/x.tif') and n.split('/')[0] not in exclude and int(n.split('_z')[1].split('_')[0])<10000]
  for idx in np.unique(np.linspace(0,len(names)-1,min(300,len(names)),dtype=int)):
   checked+=1;n=names[idx];name=n.rsplit('/',1)[0];x=np.asarray(Image.open(io.BytesIO(z.read(n))))
   if min(x.shape)<13:continue
   lab,k=label(x==-1)
   for i,sl in enumerate(find_objects(lab),1):
    yy,xx=sl;hh,ww=yy.stop-yy.start,xx.stop-xx.start
    if hh>7 or ww>7:continue
    mask=(lab[sl]==i);size=mask.sum()
    if size<3 or size>25 or mask.all():continue
    h=int(hashlib.sha256(f'{name}:{i}'.encode()).hexdigest()[:8],16);yoff=2+h%(10-hh);xoff=2+(h>>8)%(10-ww);y0=yy.start-yoff;x0=xx.start-xoff
    if y0<0 or x0<0 or y0+13>x.shape[0] or x0+13>x.shape[1]:continue
    raw=lab[y0:y0+13,x0:x0+13];m=raw==i
    if (raw!=0).sum()!=size or m.tobytes() in seen:continue
    coords=np.stack([np.asarray(Image.open(io.BytesIO(z.read(name+'/'+t+'.tif'))))[y0:y0+13,x0:x0+13] for t in 'xyz'],-1)
    if not np.all(coords[m]==-1) or np.any(coords[~m]<0) or not np.isfinite(coords[~m]).all() or coords[~m,2].max()>=12652:continue
    seen.add(m.tobytes());out.append([name,i,y0,x0,int(size),hh,ww,hashlib.sha256(m.tobytes()).hexdigest()]);break
   if len(out)>=40:break
  if len(out)>=40:break
 print(json.dumps(dict(chart_scan_count=checked,selected=out),indent=2))
if __name__=='__main__':main()
