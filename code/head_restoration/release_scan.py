"""Short cold releases of the prepared target, retaining native dynamics and unrestricted flip proposals."""
import sys,numpy as np,ctypes as ct
from pathlib import Path
sys.path.insert(0,str(Path('fit1000').resolve()))
from server import Engine
def engine(n,k,seed):
 z=np.load('fit1000/target.npz');R,X,F=z['R'],z['X'],z['F']
 w=np.load('coarse/fit.npz' if n==400 else 'fit1000/fit.npz');u,q=w['u'],w['q']
 e=Engine();e.lib.set_pair_law(2);e.lib.fbp_particle_mobility(ct.c_double(.1));W=8/n*(q@q.T);np.fill_diagonal(W,0)
 m=dict(area=80,tension=0,gas=5,exterior=5,bulk=100,mobility=.0002,gasGamma=5/3,dt=.01,kappa=k,epsilon=0,meshTangentialDrag=1,meshFlipRate=0,meshPortals=1,seed=seed)
 e.initialize(dict(reference=R.tolist(),vertices=X.tolist(),faces=F.tolist(),positions=u.tolist(),phi=W.tolist(),params=dict(temperature=.004,membrane=m),scenarioSettings=dict(remesh_interval=0,bending_discretization='steiner')))
 edges=np.unique(np.sort(F[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
 l=np.linalg.norm(R[edges[:,0]]-R[edges[:,1]],axis=1).mean()
 e.set_gompper_kroll(.3,seed+1000000,1.67,8,l/1.67**.5,l*1.67**.5)
 return e
if __name__=='__main__':
 n,k,seed=int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]);e=engine(n,k,seed);xs=[];fs=[];err=''
 for j in range(5):
  s=e.output();xs.append(s['vertices']);fs.append(s['faces'])
  if j<4:
   try:e.check(e.lib.fbp_step(10))
   except ValueError as ex:err=str(ex);break
 np.savez_compressed(f'releases/{n}_{k}_{seed}.npz',X=xs,F=fs,err=err)
