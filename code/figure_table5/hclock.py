import time,sys,pickle,numpy as np
from pathlib import Path
root=Path.cwd();sys.path.insert(0,str(root/'matched9600'))
from run import setup,Q,U,F,H,R,patch
clock=time.perf_counter
e=setup(H,U,900);pt=np.asarray(e.output()['physical']);load=np.zeros(len(R));e.lib.target_radial_load(load);height=(H*R).sum(1)
for seed in [2024,2025]:
 u=np.random.default_rng(517+seed).normal(size=U.shape);u/=np.linalg.norm(u,axis=1)[:,None];e=setup(R,u,seed,pt);bits=np.zeros(len(patch),bool);rg=np.random.default_rng(seed+317);t=clock()
 for k in range(48):
  e.check(e.lib.registered_step(height,load,8e5))
  for j in rg.choice(len(patch),8,replace=False):
   a,b=patch[j,2:4] if bits[j] else patch[j,:2];ok=e.lib.try_link(int(a),int(b));assert ok>=0
   if ok:bits[j]=~bits[j]
  if k in (15,47):print('forward',seed,k+1,clock()-t,flush=True)
