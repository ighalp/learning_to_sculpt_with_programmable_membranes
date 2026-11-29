"""Open height patch; two-stage local/global flattening and SI S4/S5 material encoding."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import connected_components
norm=lambda x:np.linalg.norm(x,axis=-1)
def patch():
 z=np.load('scan.npz');tri=z['v'][z['f']]
 x=np.linspace(-.66,.66,39);y=np.linspace(-.85,.64,45)
 xx,yy=np.meshgrid(x,y);p=np.c_[xx.ravel(),yy.ravel()];height=np.full(len(p),-np.inf)
 for t in tri:
  a,b,c=t;mat=np.column_stack([b[:2]-a[:2],c[:2]-a[:2]])
  if abs(np.linalg.det(mat))<1e-10:continue
  ids=np.flatnonzero(((p>=t[:,:2].min(0))&(p<=t[:,:2].max(0))).all(1))
  if not len(ids):continue
  uv=(p[ids]-a[:2])@np.linalg.inv(mat).T
  keep=(uv.min(1)>=-1e-9)&(uv.sum(1)<=1+1e-9)
  ii=ids[keep];height[ii]=np.maximum(height[ii],a[2]+uv[keep]@(t[1:,2]-a[2]))
 keep=(p[:,0]/.50)**2+((p[:,1]+.105)/.685)**2<=1
 f=[];nx=len(x)
 for i in range(len(p)-nx-1):
  if i%nx==nx-1:continue
  a,b,c,d=i,i+1,i+nx+1,i+nx
  for t in ([(a,b,c),(a,c,d)] if (i+i//nx)%2 else [(a,b,d),(b,c,d)]):
   if keep[list(t)].all() and np.isfinite(height[list(t)]).all():f.append(t)
 ids,iv=np.unique(f,return_inverse=True)
 return np.c_[p,height][ids],iv.reshape(-1,3)
def setup():
 h,f=patch(); n=len(h);m=len(f);P=h[f[:,1:]]-h[f[:,0,None]]
 E=np.linalg.cholesky(P@P.transpose(0,2,1));inv=np.linalg.inv(E)
 D=inv@np.array([[-1.,1.,0.],[-1.,0.,1.]])
 grad=coo_matrix((D.ravel(),(np.repeat(np.arange(2*m),3),np.repeat(f[:,None],2,axis=1).ravel())),shape=(2*m,n)).tocsr()
 area=np.linalg.det(E)*.5;w=np.repeat(area,2);B=grad.T.multiply(w).tocsr()
 solve=splu((B@grad)[1:,1:].tocsc()).solve
 u=h[:,:2].copy();u-=u[:1].copy()
 lam=.72;mu=lam**-.5
 # Mapping FROM target to sheet: the prescribed singular values are reciprocal stretches.
 for scales in ([1.,1.],[1/lam,1/mu]):
  u*=scales
  for it in range(1200):
   j=(grad@u).reshape(m,2,2)
   l,v,r=np.linalg.svd(j);l[:,:,-1]*=np.linalg.det(l@r)[:,None]
   proj=(l*np.array(scales))@r
   new=np.vstack([np.zeros(2),solve((B@proj.reshape(-1,2))[1:])])
   step=norm(new-u).max();u=new
   if step<3e-7:break
  print(scales,it,step,flush=True)
 j=(grad@u).reshape(m,2,2);assert np.all(np.linalg.det(j)>0)
 l,v,r=np.linalg.svd(j);n0=r[:,0];n1=np.c_[-n0[:,1],n0[:,0]]
 du=u[f[:,1:]]-u[f[:,0,None]];Finv=np.linalg.inv(du);tangent=Finv@P
 cross=np.cross(P[:,0],P[:,1]);nv=np.zeros_like(h)
 for ids in f.T:np.add.at(nv,ids,cross)
 nv/=norm(nv)[:,None]
 dn=Finv@(nv[f[:,1:]]-nv[f[:,0,None]])
 b=-(dn@tangent.transpose(0,2,1));b=.5*(b+b.transpose(0,2,1))
 off=np.einsum('ti,tij,tj->t',n0,b,n1)
 thickness=.002
 import os
 factor=float(os.environ.get('TWIST_FACTOR','2'))   # 2: least-squares minimizer of |b - b*|; 4: printed Eq. S5
 twist=factor*thickness*off/(lam**2-mu**2)
 theta=np.arctan2(n0[:,1],n0[:,0]);u-=u.mean(0)
 np.savez(os.environ.get('BLUEPRINT','blueprint.npz'),u=u,f=f,top=theta+twist/2,bottom=theta-twist/2,lam=lam,mu=mu,h=thickness)
 np.savez('target.npz',x=h,f=f)
 print('mesh',m,'stretch fit rms',np.sqrt(np.average(np.sum((1/v-[lam,mu])**2,1),weights=area)),'abs twist deg q50/95/max',np.percentile(np.abs(np.degrees(twist)),[50,95,100]))
if __name__=='__main__':setup()
