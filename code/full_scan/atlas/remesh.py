from topology import base
import numpy as np
from scipy.spatial import ConvexHull,cKDTree
z=np.load(base/'registered.npz');r,v,f=z['r'],z['v'],z['f']
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def interp(d):
 inv=np.linalg.inv(r[f].transpose(0,2,1));ids=cKDTree(unit(r[f].mean(1))).query(d,k=50)[1];raw=np.einsum('nkij,nj->nki',inv[ids],d);weights=raw/np.where(raw.sum(2,keepdims=True)>0,raw.sum(2,keepdims=True),np.nan)
 score=np.nan_to_num(weights.min(2),nan=-1e20);k=score.argmax(1);miss=score.max(1)<-1e-8;idx=ids[np.arange(len(d)),k];w=weights[np.arange(len(d)),k]
 for i in np.where(miss)[0]:
  a=inv@d[i];j=np.argmax(a.min(1));assert a[j].min()>-1e-7;idx[i]=j;w[i]=a[j]/a[j].sum()
 return (v[f[idx]]*w[:,:,None]).sum(1)
d=np.load(base.parent/'improved/high1000/target.npz');R,F=d['R'],d['F'];H=interp(R);np.savez(base/'joint/target.npz',R=R,F=F,X=H)
a,b,c=H[F].transpose(1,0,2);q=2*np.sqrt(3)*np.linalg.norm(np.cross(b-a,c-a),axis=1)/(((b-a)**2+(c-a)**2-(b-a)*(c-a)).sum(1));print('quality',q.min(),np.percentile(q,[.1,1,5]),'flipped radial',((a*np.cross(b,c)).sum(1)<0).sum())
