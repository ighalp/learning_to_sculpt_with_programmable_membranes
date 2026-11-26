"""Joint generation diversity on one subject and common-random-number charge intervention."""
from pathlib import Path
import sys, pickle,itertools,csv
import numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here/'solver'))
from experiment import chain
from forward import R,U,Q,root
w=pickle.load(open(root/'model.pkl','rb'))
with np.load(root/'terminal_bank.npz') as b:
 start=tuple(b[k][0].copy() for k in ('X','u','e'))
q0=Q.copy();rng=np.random.default_rng(147)
ref=chain(w,start,4400)
for tag,q in [('permuted',q0[rng.permutation(len(Q))]),('zero',np.zeros_like(q0))]:
 Q[:]=q
 test=chain(w,start,4400)
 print(tag,{k:np.max(np.abs(test[k].astype(float)-ref[k].astype(float))) for k in ('X','u','e')})
Q[:]=q0
with open(here/'diversity.csv','w') as f:
 writer=csv.writer(f);writer.writerow(['group','i','j','vertex_RMS','rigid_aligned_RMS','material_height_RMS_after_dipole_removal'])
 for name,key in [('prepared','data/{}'),('empirical','empirical_{}'),('fixed terminal',None)]:
  if key:ends=[np.load(root/(key.format((2024+i) if name=='prepared' else i)+'.npz'))['X'][0 if name=='prepared' else -1].astype(float) for i in range(8)]
  else:ends=[ref['X'][-1]]+[chain(w,start,4400+i)['X'][-1] for i in range(1,8)]
  for i,j in itertools.combinations(range(8),2):
   a,b=ends[i],ends[j];raw=np.sqrt(((a-b)**2).sum(1).mean())
   h=((a-b)*R).sum(1);coef=np.linalg.lstsq(R,h,rcond=None)[0];local=np.sqrt(np.mean((h-R@coef)**2))
   a=a-a.mean(0);b=b-b.mean(0);u,s,vt=np.linalg.svd(a.T@b);u[:,-1]*=np.linalg.det(u@vt)
   aligned=(((a@(u@vt)-b)**2).sum(1).mean())**.5
   writer.writerow([name,i,j,raw,aligned,local])
