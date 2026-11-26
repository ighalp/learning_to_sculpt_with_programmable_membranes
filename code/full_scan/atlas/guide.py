import numpy as np
from pathlib import Path
from scipy.sparse import coo_matrix,diags
base=Path(__file__).resolve().parent;z=np.load(base/'run/target.npz');R,F,H=z['R'],z['F'],z['X']
i,j=F.ravel(),F[:,[1,2,0]].ravel();A=coo_matrix((np.ones(len(i)),(i,j)),shape=(len(R),len(R))).tocsr();A=A+A.T;A.data[:]=1;A=diags(1/np.asarray(A.sum(1)).ravel())@A
order=np.lexsort(np.sort(np.c_[i,j],axis=1).T);pairs=(order//3).reshape(-1,2);guides=[]
for k in range(17):
 x=.76**k*H+(1-.76**k)*R;orig=x.copy()
 for it in range(100):
  a,b,c=x[F].transpose(1,0,2);n=np.cross(b-a,c-a);m=np.linalg.norm(n,axis=1);n/=m[:,None];q=np.sqrt(3)*m/(((b-a)**2+(c-a)**2-(b-a)*(c-a)).sum(1));dot=(n[pairs[:,0]]*n[pairs[:,1]]).sum(1)
  bad=np.unique(np.r_[F[q<.24].ravel(),F[pairs[dot<-.72]].ravel()])
  if not len(bad):break
  x[bad]+=.35*((A@x)[bad]-x[bad])
 guides.append(x)
 print(k,it,np.linalg.norm(x-orig,axis=1).max())
np.save(base/'run/guide.npy',guides)
