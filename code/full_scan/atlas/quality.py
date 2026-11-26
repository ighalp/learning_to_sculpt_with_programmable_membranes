import numpy as np
from scipy.sparse import coo_matrix,diags
from topology import base
p=base/'joint/target.npz';z=np.load(p);R,F,X=z['R'],z['F'],z['X'];orig=X.copy()
i,j=F.ravel(),F[:,[1,2,0]].ravel();A=coo_matrix((np.ones(len(i)),(i,j)),shape=(len(X),len(X))).tocsr();A=A+A.T;A.data[:]=1;A=diags(1/np.asarray(A.sum(1)).ravel())@A
ei=np.sort(np.c_[i,j],axis=1);order=np.lexsort(ei.T);pairs=(order//3).reshape(-1,2)
for k in range(400):
 a,b,c=X[F].transpose(1,0,2);n=np.cross(b-a,c-a);mag=np.linalg.norm(n,axis=1);n/=mag[:,None];q=np.sqrt(3)*mag/(((b-a)**2+(c-a)**2-(b-a)*(c-a)).sum(1))
 dot=(n[pairs[:,0]]*n[pairs[:,1]]).sum(1);bad=np.unique(np.r_[F[q<.30].ravel(),F[pairs[dot<-.68]].ravel()])
 if not len(bad):break
 sm=A@X;X[bad]+=.3*(sm[bad]-X[bad])
print('quality patch',k,q.min(),dot.min(),(np.linalg.norm(X-orig,axis=1)>1e-8).sum())
np.savez(p,R=R,F=F,X=X)
