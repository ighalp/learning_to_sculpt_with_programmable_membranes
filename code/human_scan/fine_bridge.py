from physical import root,unit
from fine import weights
from scipy.special import sph_harm_y
import numpy as np
def sample_path(d,h,seed,forward):
 theta=np.arccos(d[:,1]);phi=np.arctan2(d[:,0],d[:,2]);A=[]
 for l in range(1,7):
  for m in range(-l,l+1):
   z=sph_harm_y(l,abs(m),theta,phi);A.append((z.real if m>=0 else z.imag)/(1+l))
 A=np.stack(A,1);A/=np.sqrt(np.mean((A*A).sum(1)));rng=np.random.default_rng(seed)
 x=h.copy() if forward else np.zeros_like(h);goal=np.zeros_like(h) if forward else h
 out=[]
 for k in range(41):
  out.append(np.exp(x));remaining=40-k
  if not remaining:break
  a=1/remaining;x+=(goal-x)*a+.10*np.sqrt((1-a)/40)*(A@rng.normal(size=A.shape[1]))
 return np.array(out)
def main():
 z=np.load(root/'fine.npz');q=np.load(root/'smooth.npz')['q'];d=z['dirs']
 from smooth import decode
 pred=decode(q,d)
 rev=sample_path(d,np.log(pred),875,False);fw=sample_path(d,np.log(z['scan']),302,True)
 # Each angular label also has independent forward / reverse latent bridge noise.
 def angles(goal,seed,forward):
  rng=np.random.default_rng(seed);Z=rng.normal(size=goal.shape);x,end=(goal.copy(),Z) if forward else (Z,goal);out=[]
  for k in range(41):
   out.append(unit(x));n=40-k
   if n:
    a=1/n;x+=(end-x)*a+np.sqrt((1-a)/40)*rng.normal(size=x.shape)
  return out
 np.savez_compressed(root/'fine_bridge.npz',forward=fw,reverse=rev,forward_u=angles(np.load(root/'fit.npz')['u'],154,True),reverse_u=angles(unit(q),867,False))
if __name__=='__main__':main()
