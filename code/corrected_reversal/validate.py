"""Compare forward and generative joint statistics on independent test paths.
Usage: OPENBLAS_NUM_THREADS=1 python validate.py SOLVER OUTPUT_CSV
"""
import csv,pickle,sys
from pathlib import Path
import numpy as np
solver=Path(sys.argv[1]).resolve();sys.path.insert(0,str(solver))
from experiment import chain,valid
from forward import H,R,U,F
from reverse_model import unit
m=pickle.load(open(solver/'model.pkl','rb'))
rows=[]
def metrics(seq,name,trial,back):
 X,u,e=(seq[key][::-1] if back else seq[key] for key in ('X','u','e'))
 for k,(x,v,l) in enumerate(zip(X,u,e)):
  delta=x.astype(float)-H
  transverse=delta-(delta*R).sum(1)[:,None]*R
  rows.append(dict(group=name,trial=trial,k=k,links=l.sum(),changed=np.count_nonzero(l!=e[k-1]) if k else 0,
   tangent=np.sqrt(np.mean((transverse**2).sum(1))),sphere=np.sqrt(np.mean((x-R)**2)),
   align=(u[k]*U).sum(1).mean(),lag=(v*u[k-1]).sum(1).mean() if k else 1.,
   height=np.sqrt(np.mean((delta*R).sum(1)**2))))
for i in range(8):
 f=dict(np.load(solver/'data'/f'{2024+i}.npz'))
 metrics(f,'forward',i,False)
 terminal=[np.asarray(f[key][-1],dtype=bool if key=='e' else float) for key in ('X','u','e')]
 gen=chain(m,terminal,8100+i)
 metrics(gen,'matched terminal',i,True)
 metrics(dict(np.load(solver/f'sample{i}.npz')),'fresh sphere',i,True)
 if (solver/'terminal_bank.npz').exists():
  with np.load(solver/'terminal_bank.npz') as bank:
   rng=np.random.default_rng(9071+i);idx=int(rng.integers(len(bank['X'])))
   start=tuple(bank[key][idx].copy() for key in ('X','u','e'))
  emp=chain(m,start,int(rng.integers(2**31)))
  metrics(emp,'empirical prior',i,True)
  for tag,seq in [('matched',gen),('empirical',emp)]:
   np.savez_compressed(solver/f'{tag}_{i}.npz',**seq)
with open(sys.argv[2],'w') as stream:
 w=csv.DictWriter(stream,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
