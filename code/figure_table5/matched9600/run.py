from pathlib import Path
import argparse,ctypes as ct
import numpy as np
from server import Engine
root=Path(__file__).resolve().parent
z=np.load(root/'target.npz');R,H,F=z['R'],z['X'],z['F']
fit=np.load(root/'fit.npz');U=fit['u'];Q=np.load(root/'fit4.npz')['q'];patch=np.load(root/'flips.npy')
axes=np.random.default_rng(171).normal(size=(32,3));axes/=np.linalg.norm(axes,axis=1)[:,None]
ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
def setup(x,u,seed,pt=None):
 e=Engine();e.lib.set_pair_law(4);e.lib.fbp_particle_mobility(ct.c_double(.1))
 W=(8/len(Q))*(Q@Q.T);np.fill_diagonal(W,0)
 m=dict(area=80,tension=0,gas=5,exterior=5,bulk=100,mobility=.0002,gasGamma=5/3,dt=.000004,kappa=.15,epsilon=0,meshTangentialDrag=1,meshFlipRate=0,meshPortals=1,seed=seed)
 e.initialize(dict(reference=R.tolist(),vertices=x.tolist(),faces=F.tolist(),positions=u.tolist(),phi=W.tolist(),params=dict(temperature=.004,membrane=m),scenarioSettings=dict(remesh_interval=0,bending_discretization='steiner')))
 e.set_gompper_kroll(0,seed+9181,1.67,1.,.035,.095)
 e.lib.target_radial_load.argtypes=[ptr];e.lib.registered_step.argtypes=[ptr,ptr,ct.c_double]
 if pt is not None:
  e.lib.configure_target.argtypes=[ct.c_int,ptr,ct.c_int,ptr,ct.c_int,ptr]
  e.lib.configure_target(len(F),H[F].mean(1),len(U),pt,32,axes)
  e.lib.set_memory_weights.argtypes=[ct.c_double,ct.c_double];e.check(e.lib.set_memory_weights(0.,20.))
 return e
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('seed',type=int);ap.add_argument('correct',type=int,choices=(0,1));args=ap.parse_args()
 e=setup(H,U,900);pt=np.asarray(e.output()['physical']);load=np.zeros(len(R));e.lib.target_radial_load(load)
 rng=np.random.default_rng(517+args.seed);u=rng.normal(size=U.shape);u/=np.linalg.norm(u,axis=1)[:,None]
 e=setup(R,u,args.seed,pt);height=(H*R).sum(1);stiff=8e5
 bits=np.zeros(len(patch),bool);xs=[];fs=[];us=[];rg=np.random.default_rng(args.seed+317)
 for k in range(49):
  s=e.output();xs.append(np.asarray(s['vertices']));fs.append(np.asarray(s['faces']));us.append(np.asarray(s['positions']))
  np.savez_compressed(root/f'run_{args.seed}_{args.correct}.npz',X=xs,F=fs,u=us,load=load,K=stiff)
  print(k,flush=True)
  if k==48:break
  e.check(e.lib.registered_step(height,load*args.correct,stiff))
  for j in rg.choice(len(patch),8,replace=False):
   a,b=patch[j,2:4] if bits[j] else patch[j,:2]
   ok=e.lib.try_link(int(a),int(b));assert ok>=0
   if ok:bits[j]=~bits[j]
