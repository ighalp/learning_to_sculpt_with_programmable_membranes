from pathlib import Path
import sys,numpy as np,ctypes as ct
from server import Engine
root=Path(__file__).resolve().parents[1]
def init(n,law,seed):
 z=np.load(root/'fit1000/target.npz');R,X,F=z['R'],z['X'],z['F']
 w=np.load(root/('coarse/fit.npz' if n==400 else 'fit1000/fit.npz'));u,q=w['u'],w['q'];e=Engine()
 e.lib.set_pair_law(law);e.lib.fbp_particle_mobility(ct.c_double(.1));W=(8/n)*(q@q.T)/(np.pi if law==5 else 1);np.fill_diagonal(W,0)
 m=dict(area=80,tension=0,gas=5,exterior=5,bulk=100,mobility=.0002,gasGamma=5/3,dt=.002,kappa=.15,epsilon=0,meshTangentialDrag=1,meshFlipRate=0,meshPortals=1,seed=seed)
 e.initialize(dict(reference=R.tolist(),vertices=X.tolist(),faces=F.tolist(),positions=u.tolist(),phi=W.tolist(),params=dict(temperature=.004,membrane=m),scenarioSettings=dict(remesh_interval=0,bending_discretization='steiner')))
 e.set_gompper_kroll(0,seed+9181,1.67,1.,.116,.194);return e
if __name__=='__main__':
 n,law,seed=map(int,sys.argv[1:]);e=init(n,law,seed);xs=[];fs=[];rej=[];flip=[]
 rng=np.random.default_rng(seed+555)
 for k in range(201):
  s=e.output()
  if k%50==0:xs.append(s['vertices']);fs.append(s['faces'])
  if k<200:
   rej.append(e.lib.pilot_euler());f=np.asarray(s['faces']);i,j=rng.choice(f[rng.integers(len(f))],2,replace=False);flip.append(e.lib.try_link(int(i),int(j)))
 np.savez_compressed(root/f'longlaw/{n}_{law}_{seed}.npz',X=xs,F=fs,rejections=rej,flips=flip)
