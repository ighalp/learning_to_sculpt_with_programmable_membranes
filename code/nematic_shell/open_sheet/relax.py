"""Free-boundary overdamped immersion with metric strain and signed bending."""
import sys,ctypes
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
def norm(x):return np.linalg.norm(x,axis=-1)
def dot(x,y):return (x*y).sum(-1)
def simulate(protocol,twist,audit=False):
 import os
 d=np.load(os.environ.get('BLUEPRINT','blueprint.npz'));u=d['u'];f=d['f'];nt=len(f);nv=len(u)
 f32=np.ascontiguousarray(f,np.int32)
 check=ctypes.CDLL(str(Path('local_contact.so').resolve())).contact_marks
 check.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
 def feasible(y,mask):
  return check(len(f),np.ascontiguousarray(y,dtype=float).ctypes.data,f32.ctypes.data,mask.ctypes.data)==0
 theta=(d['top']+d['bottom'])/2;delta=(d['top']-d['bottom'])*twist
 n=np.c_[np.cos(theta),np.sin(theta)];v=np.c_[-n[:,1],n[:,0]]
 edges=f[:,[0,1,1,2,2,0]].reshape(-1,2);op=f[:,[2,0,1]].ravel()
 ed,iv,count=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
 iv=iv.ravel();order=iv.argsort();start=np.r_[0,count.cumsum()[:-1]];pair=start[count==2]
 t0=order[pair];t1=order[pair+1];i,j=edges[t0].T;k=op[t0];l=op[t1];hinge=np.c_[i,j,k,l]
 e=u[j]-u[i];g=u[k]-u[i];p=u[l]-u[i];du=np.stack([e,g],axis=1)
 lam=np.einsum('ti,tij->tj',p,np.linalg.inv(du))
 tri=u[f];a=.5*np.abs(np.linalg.det(tri[:,1:]-tri[:,0,None]));A=np.repeat(a,3);wt=np.bincount(iv,weights=A)
 ue=u[edges[:,1]]-u[edges[:,0]];ld0=norm(ue);le0=norm(u[ed[:,1]]-u[ed[:,0]])
 ws=np.sqrt(wt/3)/le0
 # Signed height jump residual approximates curvature integrated across a pair.
 length=norm(e);width=(a[t0//3]+a[t1//3])/length
 wb=d['h']*np.sqrt(length*width/12)/(width**2)
 ids=np.concatenate([((3*ed[:,:,None])+np.arange(3)).ravel(),((3*hinge[:,:,None])+np.arange(3)).ravel()])
 rows=np.r_[np.repeat(np.arange(len(ed)),6),np.repeat(len(ed)+np.arange(len(i)),12)]
 mass=np.bincount(f.ravel(),weights=np.repeat(a/3,3));drag=diags(np.repeat(mass,3))
 def preferred(act):
  lo=float(d['lam'])**act;hi=float(d['mu'])**act
  lens=np.hypot(lo*dot(ue,np.repeat(n,3,axis=0)),hi*dot(ue,np.repeat(v,3,axis=0)))
  goal=np.bincount(iv,weights=A*lens)/wt
  b=(lo**2-hi**2)/(2*d['h'])*delta[:,None,None]*(n[:,:,None]*v[:,None,:]+v[:,:,None]*n[:,None,:])
  B=.5*(b[t0//3]+b[t1//3])
  quad=lambda q:np.einsum('ni,nij,nj->n',q,B,q)
  return goal,.5*(quad(p)-lam[:,0]*quad(e)-lam[:,1]*quad(g))
 def energy(x,ref,jac=False):
  s=x[ed[:,1]]-x[ed[:,0]];lengths=norm(s)
  ex=x[j]-x[i];gx=x[k]-x[i];px=x[l]-x[i]
  normal=np.cross(ex,gx);area=norm(normal);normal/=area[:,None]
  res=np.r_[ws*(lengths-ref[0]),wb*(dot(px,normal)-ref[1])]
  if not jac:return .5*res@res
  alpha=dot(np.cross(px,gx),normal)/area;beta=dot(np.cross(ex,px),normal)/area
  bc=np.c_[alpha+beta-1,-alpha,-beta,np.ones(len(i))]
  dirs=s/lengths[:,None]
  values=np.r_[(np.stack([-dirs,dirs],1)*ws[:,None,None]).ravel(),(normal[:,None,:]*bc[:,:,None]*wb[:,None,None]).ravel()]
  J=coo_matrix((values,(rows,ids)),shape=(len(res),3*nv)).tocsr()
  return .5*res@res,J,J.T@res
 if audit:
  target=np.load('target.npz')['x']
  end=np.load(f'{protocol}_{twist}.npz')['X'][-1]
  ref=preferred(1.)
  rng=np.random.default_rng(402);direction=rng.normal(size=end.shape);direction/=np.linalg.norm(direction)
  for label,state in [('target',target),('endpoint',end)]:
   val,jac,gradient=energy(state,ref,True)
   fd=(energy(state+1e-6*direction,ref)-energy(state-1e-6*direction,ref))/2e-6
   assert np.isclose(fd,gradient@direction.ravel(),rtol=1e-5,atol=1e-9)
   print(protocol,twist,label,val,np.linalg.norm(gradient))
  return
 rng=np.random.default_rng(182);coef=rng.normal(size=(3,3))
 z=sum(coef[a,b]*np.sin((a+1)*2*u[:,0]+(b+1)*u[:,1]) for a in range(3) for b in range(3))
 x=np.c_[u,1e-4*z/np.std(z)];X=[x.copy()];logs=[]
 for step in range(1,241):
  act=min(1.,step/80) if protocol=='ramp' else 1.
  ref=preferred(act);en,J,gx=energy(x,ref,True)
  dx=spsolve((J.T@J+drag/65000.0).tocsc(),-gx).reshape(-1,3)
  t=min(1.,.04/max(1e-15,norm(dx).max()));slope=gx@dx.ravel()
  accepted=False
  for trial in range(20):
   ds=t*dx
   for repair in range(12):
    y=x+ds;mask=np.zeros(nv,np.int32)
    if feasible(y,mask):
     slope=gx@ds.ravel()
     if slope<=0 and energy(y,ref)<=en+1e-4*slope:accepted=True
     break
    ds[mask>0]*=.4 if repair<6 else 0.
   if accepted:break
   t*=.5
  if accepted:x=y
  else:t=0
  X.append(x.copy());logs.append([act,energy(x,ref),norm(gx),t])
 np.savez_compressed(os.environ.get('OUT',f'{protocol}_{twist}.npz'),X=np.asarray(X),log=logs)
if __name__=='__main__':simulate(sys.argv[1],int(sys.argv[2]),len(sys.argv)>3 and sys.argv[3]=="audit")
