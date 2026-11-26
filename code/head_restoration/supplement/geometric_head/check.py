from pathlib import Path
import sys
sys.path.insert(0,'/mnt/data/scan_test/bounded')
from fine import sample,unit,root
from smooth import decode
import numpy as np,csv
out=Path(__file__).resolve().parent
rng=np.random.default_rng(18573)
# Independent rays; masks use the source scan's Cartesian coordinates.
d=unit(rng.normal(size=(14000,3)));t=sample(d);g=np.load(root/'target.npz');x,y,z=(d*t[:,None]/g['scale']+g['center']).T
old=decode(np.load(root/'smooth.npz')['q'],d);r=np.load(out/'refit.npz');q=r['q'];w=r['widths'];new=np.exp(np.exp(-np.maximum(0,1-d@unit(q).T)/w**2)@np.log(np.linalg.norm(q,axis=1)))
front=d[:,2]>.60
regions={'whole head':d[:,2]>-2,'front':front,'eye region':front&(abs(x)>.22)&(abs(x)<1.15)&(y>1.42)&(y<2.02),'nose region':front&(abs(x)<.42)&(y>.70)&(y<1.45),'mouth region':front&(abs(x)<.75)&(y>.06)&(y<.65)}
with (out/'errors.csv').open('w') as f:
 wr=csv.writer(f);wr.writerow(['region','rays','old RMS','new RMS'])
 for name,mask in regions.items():
  row=[name,mask.sum(),np.mean((old[mask]-t[mask])**2)**.5,np.mean((new[mask]-t[mask])**2)**.5];wr.writerow(row);print(row)
