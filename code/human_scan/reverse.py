"""Gaussian bridge in log radial displacement and latent angular particle coordinates."""
from physical import root,R,F,X,N,unit
from scipy.spatial import ConvexHull, cKDTree
from scipy.special import sph_harm_y
import numpy as np
def radii(points,faces,directions):
 a=points[faces[:,0]];b=points[faces[:,1]]-a;c=points[faces[:,2]]-a;n=np.cross(b,c);norm=(n*n).sum(1);out=[]
 for d in directions:
  den=n@d;t=np.divide((a*n).sum(1),den,out=np.full(len(a),-1.),where=abs(den)>1e-12)
  h=t[:,None]*d-a;u=(np.cross(h,c)*n).sum(1)/norm;v=(np.cross(b,h)*n).sum(1)/norm
  hit=(t>0)&(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)
  if not hit.any():raise ValueError('Uncovered direction')
  out.append(max(t[hit]))
 return np.array(out)
def decode(q):
 dirs=unit(q);faces=ConvexHull(dirs).simplices
 return np.log(radii(q,faces,R)),dirs
def bridge(q,seed,forward=False,target_pair=None):
 rng=np.random.default_rng(seed);logr,dirs=decode(q) if target_pair is None else target_pair
 theta=np.arccos(R[:,2]);phi=np.arctan2(R[:,1],R[:,0]);Y=[]
 for l in range(1,7):
  for m in range(-l,l+1):
   h=sph_harm_y(l,abs(m),theta,phi)
   Y.append((h.real if m>=0 else h.imag)/(l+1))
 A=np.stack(Y,1);A=A/np.sqrt(np.mean((A*A).sum(1)))
 terminal_y=rng.normal(size=(N,3))
 z,goal=(logr.copy(),np.zeros(len(R))) if forward else (np.zeros(len(R)),logr)
 y,end=(dirs.copy(),terminal_y) if forward else (terminal_y,dirs)
 XX=[];uu=[]
 for k in range(41):
  XX.append(R*np.exp(z[:,None]));uu.append(unit(y))
  remaining=40-k
  if not remaining:break
  frac=1/remaining;sd=np.sqrt((1-frac)/40)
  z+=(goal-z)*frac+.10*sd*(A@rng.normal(size=A.shape[1]))
  y+=(end-y)*frac+1.*sd*rng.normal(size=y.shape)
 return np.array(XX),np.array(uu)
def main():
 i=np.arange(N);cz=1-2*(i+.5)/N;az=i*np.pi*(3-np.sqrt(5));dirs=np.c_[np.cos(az)*np.sqrt(1-cz**2),cz,np.sin(az)*np.sqrt(1-cz**2)]
 q=dirs*radii(X,F,dirs)[:,None]
 # For a ray d inside an angular triangle with unit-direction columns U,
 # 1/r(d) = sum_j (U^{-1} d)_j / r_j. Fit all magnitudes from the training mesh.
 faces=ConvexHull(dirs).simplices;inverse=np.linalg.inv(dirs[faces].transpose(0,2,1))
 weights=np.einsum('fij,nj->nfi',inverse,R);idx=np.argmax(weights.min(2),axis=1)
 active=weights[np.arange(len(R)),idx];assert active.min()>-1e-7
 A=np.zeros((len(R),N));A[np.arange(len(R))[:,None],faces[idx]]=active
 y0=1/np.linalg.norm(q,axis=1);tar=1/np.linalg.norm(X,axis=1)
 y=np.linalg.solve(A.T@A+.05*np.eye(N),A.T@tar+.05*y0)
 assert y.min()>0
 q=dirs/y[:,None]
 # Generate a forward path from the observed simulation target itself, and then
 # a fresh reverse path conditioned only on the encoded charges.
 exact=(np.log(np.linalg.norm(X,axis=1)),np.load(root/'fit.npz')['u'])
 fw,fu=bridge(q,155,True,exact)
 oracle,ou=bridge(q,8042,False,exact)
 rv,ru=bridge(q,8401)
 np.savez_compressed(root/'bridge.npz',q=q,forward=fw,forward_u=fu,reverse=rv,reverse_u=ru,oracle=oracle,oracle_u=ou)
if __name__=='__main__':main()
