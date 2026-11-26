from topology import *
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import splu
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def material(v,f):
 # Same normalized curvature flow and local regularization as for the full scan.
 a,b,c=v[f].transpose(1,0,2);area=np.linalg.norm(np.cross(b-a,c-a),axis=1);rows=[];cols=[];values=[]
 for j in range(3):
  h,i,k=f[:,j],f[:,(j+1)%3],f[:,(j+2)%3];w=((v[i]-v[h])*(v[k]-v[h])).sum(1)/area.clip(1e-15)*.5
  rows.extend([i,k]);cols.extend([k,i]);values.extend([w,w])
 W=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(len(v),len(v))).tocsc();L=diags(np.asarray(W.sum(1)).ravel())-W
 adj=W.copy();adj.data[:]=1;adj=diags(1/np.asarray(adj.sum(1)).ravel())@adj;x=v.copy()
 for it in range(250):
  a,b,c=x[f].transpose(1,0,2);mass=np.bincount(f.ravel(),np.repeat(np.linalg.norm(np.cross(b-a,c-a),axis=1)/6,3))
  x-=np.average(x,axis=0,weights=mass);r=unit(x)
  for j in range(100):
   a,b,c=r[f].transpose(1,0,2);det=(a*np.cross(b,c)).sum(1);bad=np.unique(f[det<1e-10])
   if len(bad)==0:return r
   if len(bad)>40:break
   r[bad]=unit(.5*r[bad]+.5*(adj@r)[bad])
  x=splu((diags(mass)+.012*L).tocsc()).solve(mass[:,None]*x);x/=np.sqrt(np.average((x*x).sum(1),weights=mass))
 raise ValueError('reference not one-to-one')
if __name__=='__main__':
 z=np.load(base/'registered.npz');v,f=z['v'],z['f']
 for nv in [1000,2500,4802]:
  alg=vtk.vtkQuadricDecimation();alg.SetInputData(poly(v,f));alg.SetTargetReduction(1-(2*nv-4)/len(f));alg.VolumePreservationOn();alg.Update();x,ff=arrays(alg.GetOutput());stats(x,ff);r=material(x,ff)
  np.savez_compressed(base/f'meshcode{nv}.npz',X=x,R=r,F=ff);print(nv,x.shape,len(ff),flush=True)
