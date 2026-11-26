"""Localized vector displacement code on the registered material sphere."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import solve
from pathlib import Path
base=Path(__file__).resolve().parent
unit=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True)
def decode(d,p):
 def part(x):return x+np.exp(-np.maximum(0,1-x@p['site'].T)/p['width']**2)@p['coef']
 return np.vstack([part(x) for x in np.array_split(d,max(1,len(d)//500))])
if __name__=='__main__':
 z=np.load(base/'registered.npz');v,r,f=z['v'],z['r'],z['f'];rng=np.random.default_rng(181)
 # Additional interior observations represent large original triangles, including the fitted neck disk.
 area=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)
 fi=rng.choice(len(f),6000,p=area/area.sum());b=rng.dirichlet([1,1,1],len(fi));train=unit((r[f[fi]]*b[:,:,None]).sum(1))
 d=np.vstack([r,train]);y=np.vstack([v,(v[f[fi]]*b[:,:,None]).sum(1)])-d
 t=cKDTree(d);D=np.empty((len(d),1000));sites=[];width=[];ct=0;res=y.copy()
 for w,count in [(.55,30),(.29,65),(.16,130),(.09,200),(.055,175),(.045,180),(.03,150),(.022,70)]:
  c=r[::max(1,int(w*12))];co=t.sparse_distance_matrix(cKDTree(c),min(2,3.8*w),output_type='coo_matrix');co.data=np.exp(-co.data**2/(2*w*w));co=co.tocsc();norm=np.sqrt(np.asarray(co.power(2).sum(0)).ravel()).clip(1e-8);mask=np.ones(len(c),bool)
  for j in range(count):
   corr=(co.T@res)/norm[:,None];sel=np.argmax(np.where(mask,(corr*corr).sum(1),-1));mask[sel]=False;site=c[sel];col=np.exp(-np.maximum(0,1-d@site)/w**2);sites.append(site);width.append(w);D[:,ct]=col;ct+=1
   res-=col[:,None]*((col@res)/(col@col))
   if j%25==24 or j==count-1:
    A=D[:,:ct];coef=solve(A.T@A+np.eye(ct)*.00002,A.T@y,assume_a='pos');res=y-A@coef
  if ct in [600,1000]:np.savez(base/f'code{ct}.npz',site=sites,width=width,coef=coef)
 print('training RMS coordinate',np.mean(res*res)**.5)
