from pathlib import Path
import numpy as np,struct,json
from scipy.spatial import cKDTree
root=Path(__file__).resolve().parent
def glb():
 b=(root/'scan.glb').read_bytes();size=struct.unpack('<I',b[12:16])[0];g=json.loads(b[20:20+size]);data=b[28+size:]
 def get(i,dtype,dim):
  a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];return np.frombuffer(data,dtype,count=dim*a['count'],offset=v.get('byteOffset',0)+a.get('byteOffset',0)).reshape(-1,dim)
 return get(1,'<f4',3).astype(float),get(0,'<u2',1).reshape(-1,3)
def subdiv(x,f):
 x=list(x);cache={}
 def mid(a,b):
  e=tuple(sorted((a,b)))
  if e not in cache:
   v=x[a]+x[b];cache[e]=len(x);x.append(v/np.linalg.norm(v))
  return cache[e]
 out=[]
 for a,b,c in f:
  u,v,w=mid(a,b),mid(b,c),mid(c,a);out.extend([[a,u,w],[u,b,v],[v,c,w],[u,v,w]])
 return np.array(x),np.array(out)
def make():
 v,f=glb();center=np.array([0.,1.4,.1]);v=v-center
 m=np.load(root/'mesh320.npz');R,F=subdiv(m['x'],m['f'])
 a=v[f[:,0]];b=v[f[:,1]]-a;c=v[f[:,2]]-a;n=np.cross(b,c);nn=(n*n).sum(1)
 result=[]
 for d in R:
  den=n@d;t=np.divide((a*n).sum(1),den,out=np.full(len(a),-1.),where=abs(den)>1e-12);delta=t[:,None]*d-a
  u=(np.cross(delta,c)*n).sum(1)/np.maximum(nn,1e-20);w=(np.cross(b,delta)*n).sum(1)/np.maximum(nn,1e-20)
  ok=(t>0)&(u>=-1e-7)&(w>=-1e-7)&(u+w<=1+1e-7)
  cap=(-.8-center[1])/d[1] if d[1]<0 else np.inf
  hits=np.unique(np.round(t[ok & (t<cap-1e-9)],8))
  # The origin is inside the scalp. An even number of crossings leaves
  # the ray inside at the cut and the cut plane closes that ray.
  if np.isfinite(cap) and len(hits)%2==0:hits=np.append(hits,cap)
  if not len(hits):raise ValueError('Ray missed the cropped scalp')
  result.append(hits.max())
 r=np.array(result);assert np.isfinite(r).all()
 X=R*r[:,None];vol=lambda xx: abs(np.einsum('ij,ij->',xx[F[:,0]],np.cross(xx[F[:,1]],xx[F[:,2]])).sum())/6
 scale=(vol(R)/vol(X))**(1/3);X*=scale
 print('Radii',r.min()*scale,r.max()*scale,'scale',scale)
 np.savez(root/'target.npz',X=X,R=R,F=F,center=center,scale=scale)
if __name__=='__main__':make()
