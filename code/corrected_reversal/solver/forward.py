"""Forward split kernel for a coupled, dynamically triangulated membrane."""
from pathlib import Path
import numpy as np, ctypes as ct, argparse
from server import Engine
root=Path(__file__).resolve().parent
Z=np.load(root/'target.npz');R,F,H=Z['R'],Z['F'],Z['X']
guides=np.load(root/'guide.npy')
W=np.load(root/'fit.npz');Q,U=W['q'],W['u'];K=16
def unit(x):return x/np.maximum(1e-15,np.linalg.norm(x,axis=-1,keepdims=True))
def ptr(a):return a.ctypes.data_as(ct.POINTER(ct.c_double))
def patches():
 adj={}
 for j,face in enumerate(F):
  for k in range(3):
   a,b,c=face[k],face[(k+1)%3],face[(k+2)%3];adj.setdefault(tuple(sorted([a,b])),[]).append((j,c))
 rng=np.random.default_rng(213);keys=list(adj);rows=[];used=set()
 for i in rng.permutation(len(keys)):
  a,b=keys[i];(i,c),(j,d)=adj[a,b]
  admissible=True
  for x in [R,H,guides[4],guides[5],guides[6]]:
   tris=x[[[a,b,c],[a,b,d],[c,d,a],[c,d,b]]]
   ea=tris[:,1]-tris[:,0];eb=tris[:,2]-tris[:,0]
   quality=2*np.sqrt(3)*np.linalg.norm(np.cross(ea,eb),axis=1)/((ea*ea+eb*eb-ea*eb).sum(1))
   admissible &= quality.min()>.35 and (np.dot(np.cross(x[c],x[d]),x[a])*np.dot(np.cross(x[c],x[d]),x[b])<0)
  if admissible and used.isdisjoint([a,b,c,d]):
   used.update([a,b,c,d]);rows.append([a,b,c,d,i,j])
  if len(rows)==80:break
 return np.array(rows)
P=patches()
def setup(x,u,seed):
 eng=Engine();eng.lib.set_pair_law(2);eng.lib.fbp_particle_mobility(ct.c_double(.1))
 m=dict(area=80,tension=0,gas=5,exterior=5,bulk=100,mobility=.0002,gasGamma=5/3,dt=.000001,kappa=.15,epsilon=0,meshTangentialDrag=1,meshFlipRate=0,meshPortals=1,seed=seed)
 ww=8/len(Q)*Q@Q.T;np.fill_diagonal(ww,0)
 eng.initialize(dict(reference=R.tolist(),vertices=H.tolist(),faces=F.tolist(),positions=u.tolist(),phi=ww.tolist(),params=dict(temperature=.4,membrane=m),scenarioSettings=dict(remesh_interval=0,bending_discretization='steiner')))
 eng.set_gompper_kroll(0,seed+9181,1.67,1.,.035,.095)
 eng.lib.noising_split.argtypes=[ct.POINTER(ct.c_double)]*2
 # Initialize all constant mobilities on the common registered template.
 if eng.lib.noising_split(ptr(np.ascontiguousarray(x)),ptr(np.ascontiguousarray(u))) != 0:
  raise ValueError(eng.lib.fbp_error().decode())
 return eng
def make(seed):
 rng=np.random.default_rng(seed)
 h=.00035*rng.normal(size=(len(R),1))+.001*(R@rng.normal(size=3))[:,None]
 x=H+h*R;u=unit(U+.09*rng.normal(size=U.shape));e=setup(x,u,seed);bits=np.zeros(len(P),bool)
 xs=[x];us=[u];bs=[bits.copy()];attempt=[];rejections=[]
 for k in range(K):
  if seed==1999:print('step',k,flush=True)
  rejections.append(e.lib.pilot_euler());s=e.output()
  if seed==1999:print('dynamics',flush=True)
  x=guides[k+1]+.76*(np.array(s['vertices'])-guides[k])+.00020*rng.normal(size=R.shape)
  u=unit(np.array(s['positions'])+.57*rng.normal(size=U.shape))
  if e.lib.noising_split(ptr(np.ascontiguousarray(x)),ptr(np.ascontiguousarray(u)))!=0:
   raise ValueError((seed,k,e.lib.fbp_error()))
  if seed==1999:print('split',flush=True)
  candidates=rng.choice(len(P),8,replace=False);attempt.append(candidates)
  for n in candidates:
   a,b=P[n,(2 if bits[n] else 0):(4 if bits[n] else 2)]
   flip=e.lib.try_link(int(a),int(b));assert flip>=0
   if flip:bits[n]=~bits[n]
  xs.append(x);us.append(u);bs.append(bits.copy())
 np.savez_compressed(root/'data'/f'{seed}.npz',X=np.asarray(xs,dtype='f4'),u=np.asarray(us,dtype='f4'),e=bs,attempt=attempt,rejections=rejections)
if __name__=='__main__':
 import sys
 for arg in sys.argv[1:]:make(int(arg))
