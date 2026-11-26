from physical import root,R,F,X,unit
from reverse import radii
import numpy as np,csv
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
def cloud(x,f):return np.vstack((x,x[f].mean(1)))
tar=cloud(X,F);center=tar.mean(0);tc=tar-center;tree=cKDTree(tc)
def register(x,f):
 y=cloud(x,f);c=y.mean(0);y-=c;v=np.linalg.eigh(y.T@y)[1];w=np.linalg.eigh(tc.T@tc)[1]
 if np.linalg.det(v@w.T)<0:v[:,0]*=-1
 rot=[np.eye(3)]+[v@o@w.T for o in Rotation.create_group('O').as_matrix()]
 initial=sorted(rot,key=lambda r: np.mean(tree.query(y[::3]@r)[0]**2))[:3]
 best=None
 for r in initial:
  off=np.zeros(3)
  for _ in range(35):
   curr=y@r+off
   _,i=tree.query(curr);_,j=cKDTree(curr).query(tc)
   a=np.vstack((y,y[j]));b=np.vstack((tc[i],tc))
   ca=a.mean(0);cb=b.mean(0);u,s,vt=np.linalg.svd((a-ca).T@(b-cb));u[:,-1]*=np.sign(np.linalg.det(u@vt))
   rn=u@vt;tn=cb-ca@rn
   if np.max(abs(r-rn))+np.max(abs(off-tn))<1e-8:break
   r,off=rn,tn
  val=np.mean(tree.query(y@r+off)[0]**2)+np.mean(cKDTree(y@r+off).query(tc)[0]**2)
  if best is None or val<best[0]:best=val,(x-c)@r+off+center
 return best[1]
def measure(x,f):
 x=register(x,f);n=unit(x);r=np.linalg.norm(x,axis=1);tar=radii(X,F,n);t=x[f];ar=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1);w=np.bincount(f.ravel(),np.repeat(ar/3,3))
 err=np.sqrt(np.average((r-tar)**2,weights=w));ix=n[:,2]>.55
 a,b,c=n[ix].T;B=np.sqrt(w[ix,None])*np.stack([a*0+1,a,b,c,a*b,a*c,b*c,a*a-b*b,3*c*c-1],1)
 def high(h):
  v=np.sqrt(w[ix])*h[ix];return v-B@np.linalg.lstsq(B,v,rcond=None)[0]
 return [err,np.linalg.norm(high(r-tar))/np.linalg.norm(high(tar))]
if __name__=='__main__':
 rows=[];d=np.load(root/'bridge.npz')
 for tag,x in [('sphere',R),('target',X),('charge_bridge',d['reverse'][-1]),('oracle',d['oracle'][-1])]:rows.append([tag,0,*measure(x,F)])
 for p in sorted(root.glob('*_*.npz')):
  d=np.load(p)
  if 't' not in d:continue
  for i in [0,len(d['t'])//2,-1]:rows.append([p.stem,d['t'][i],*measure(d['X'][i],d['F'][i])])
 with open(root/'metrics.csv','w') as f:
  wr=csv.writer(f);wr.writerow(['run','time','radial_RMS','facial_error']);wr.writerows(rows)
 print(rows)
