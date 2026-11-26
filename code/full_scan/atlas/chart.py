from topology import *
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import splu,spsolve
from scipy.spatial import cKDTree
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
z=np.load(base/'scan.npz');v,f,n=z['v'],z['f'],int(z['n'])
nm=vtk.vtkPolyDataNormals();nm.SetInputData(poly(v,f));nm.SplittingOff();nm.ConsistencyOn();nm.AutoOrientNormalsOn();nm.Update();v,f=arrays(nm.GetOutput())
a,b,c=v[f].transpose(1,0,2);area=np.linalg.norm(np.cross(b-a,c-a),axis=1);print('ranges',area.min(),area.max(),(area<1e-12).sum(),flush=True)
def test(r):
 a,b,c=r[f].transpose(1,0,2);det=np.sum(a*np.cross(b,c),1);return (det<=0).sum(),det.min()
# Conformalized mean curvature flow fixes the input stiffness and updates the lumped mass.
row=[];col=[];vals=[]
for j in range(3):
 i0=f[:,j];i1=f[:,(j+1)%3];i2=f[:,(j+2)%3]
 w=((v[i1]-v[i0])*(v[i2]-v[i0])).sum(1)/area.clip(1e-15)*.5
 row.extend([i1,i2]);col.extend([i2,i1]);vals.extend([w,w])
W=coo_matrix((np.concatenate(vals),(np.concatenate(row),np.concatenate(col))),shape=(len(v),len(v))).tocsc();L=diags(np.asarray(W.sum(1)).ravel())-W
x=v.copy()
for k in range(150):
 a,b,c=x[f].transpose(1,0,2);area=np.linalg.norm(np.cross(b-a,c-a),axis=1)
 m=np.bincount(f.ravel(),np.repeat(area/6,3));x-=np.average(x,axis=0,weights=m);r=unit(x);bad,mind=test(r)
 if k<3 or k%10==0:print(k,bad,mind,flush=True)
 if k>=25 and bad<=10:
  adj=W.copy();adj.data[:]=1;adj=diags(1/np.asarray(adj.sum(1)).ravel())@adj
  for _ in range(100):
   a,b,c=r[f].transpose(1,0,2);ids=np.unique(f[np.sum(a*np.cross(b,c),1)<1e-12])
   if len(ids)==0:break
   r[ids]=unit(.5*r[ids]+.5*(adj@r)[ids])
  if test(r)[0]==0:break
 if bad==0:break
 x=splu((diags(m)+.007*L).tocsc()).solve(m[:,None]*x);x/=np.sqrt(np.average((x*x).sum(1),weights=m))
else:raise RuntimeError('no bijection')
print('registered',k,test(r));np.savez(base/'registered.npz',v=v,f=f,r=r,n=n)
