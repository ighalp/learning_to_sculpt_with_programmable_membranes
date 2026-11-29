import numpy as np
from scipy.spatial import cKDTree
from relax import norm
head=np.load('target.npz')['x'];f=np.ascontiguousarray(np.load('target.npz')['f'],np.int32)
cross=np.cross(head[f[:,1]]-head[f[:,0]],head[f[:,2]]-head[f[:,0]])
mass=np.bincount(f.ravel(),weights=np.repeat(norm(cross)/6,3));mass/=mass.sum()
center=mass@head;h=head-center;tree=cKDTree(head[:,:2])
def align(x):
 x=x-mass@x
 U,sv,V=np.linalg.svd((x*mass[:,None]).T@h)
 return x@(U@np.diag([1,1,np.linalg.det(U@V)])@V)
def relief(x):
 z=lambda a,b: x[tree.query([a,b])[1],2]
 nose=z(0,-.14)-.5*(z(-.24,-.14)+z(.24,-.14))
 eyes=np.mean([.5*(z(s*.17,.30)+z(s*.17,-.035))-z(s*.17,.13) for s in [-1,1]])
 lips=np.mean([.5*(z(a,-.38)+z(a,-.51))-z(a,-.46) for a in [-.035,0,.035]])
 return dict(nose=nose,eyes=eyes,lips=lips)
target=relief(h)

import sys
x=align(np.load(sys.argv[1] if len(sys.argv)>1 else 'passive_1.npz')['X'][-1]);print("registered RMS",np.sqrt(mass@(norm(x-h)**2)));print("percent of target relief",{k:100*v/target[k] for k,v in relief(x).items()})
