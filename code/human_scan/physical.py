"""Fit frozen charges and barycentric positions against target drift on a scanned head."""
import ctypes as ct,sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from server import Engine
root=Path(__file__).resolve().parent
s=np.load(root/'target.npz');R,X,F=s['R'],s['X'],s['F'];N=400;J=8.;temp=.004
def unit(a):return a/np.linalg.norm(a,axis=-1,keepdims=True)
def ptr(a):return a.ctypes.data_as(ct.POINTER(ct.c_double))
def setup(xx,u,q,seed):
 e=Engine();e.lib.set_pair_law(2);e.lib.fbp_particle_mobility(ct.c_double(.1))
 m=dict(area=80,tension=0,gas=5,exterior=5,bulk=100,mobility=.0002,gasGamma=5/3,dt=.01,kappa=.15,epsilon=0.,meshTangentialDrag=1,meshFlipRate=0,meshPortals=1,seed=seed)
 W=J/N*(q@q.T);np.fill_diagonal(W,0)
 e.initialize(dict(reference=R.tolist(),vertices=xx.tolist(),faces=F.tolist(),positions=u.tolist(),phi=W.tolist(),params=dict(temperature=temp,membrane=m),scenarioSettings=dict(remesh_interval=0,bending_discretization='steiner')))
 # Mesh edges shrink with resolution; keep sphere-calibrated wall distances fixed across each release.
 edges=np.unique(np.sort(F[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
 mean=np.linalg.norm(R[edges[:,0]]-R[edges[:,1]],axis=1).mean()
 e.set_gompper_kroll(.3,seed+1000000,1.67,8.,mean/1.67**.5,mean*1.67**.5)
 return e
def fit():
 rng=np.random.default_rng(450);a=X[F];cross=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);area=np.linalg.norm(cross,axis=1)
 faces=rng.choice(len(F),size=N,replace=False,p=area/area.sum());idx=F[faces];normal=unit(cross[faces]);B0=np.full((N,3),1/3)
 u=unit((R[idx]*B0[:,:,None]).sum(1));empty=np.zeros((N,3));eng=setup(X,u,empty,1)
 B=np.zeros((N,len(X)));v=np.empty_like(X);mu=np.empty(len(X));eng.lib.fbp_linearization(ptr(B),ptr(v),ptr(mu))
 bg=v/mu[:,None];scale=np.mean(np.sum(bg*bg,axis=1));print('background RMS force',scale**.5,flush=True)
 initq=unit((X[idx]*B0[:,:,None]).sum(1))
 def eval(y,details=False):
  qraw=y[:3*N].reshape(N,3);q=qraw-qraw.mean(0)
  logits=y[3*N:].reshape(N,3);b=np.exp(logits-logits.max(1)[:,None]);b/=b.sum(1)[:,None]
  x=(b[:,:,None]*X[idx]).sum(1);k=2*J/N;p=k*q@(q.T@x)
  f=bg.copy();np.add.at(f,idx,b[:,:,None]*p[:,None,:])
  tan=p-(normal*p).sum(1)[:,None]*normal
  V=(f*f).sum()/len(X)/scale;T=(tan*tan).sum()/N/scale
  if details:return V**.5,T**.5,q,b
  adj=f/len(X)/scale;adjp=(b[:,:,None]*adj[idx]).sum(1)+tan/N/scale
  gradq=k*(adjp@(x.T@q)+x@(adjp.T@q))+.01*q/N
  gradq-=gradq.mean(0)
  adjx=k*q@(q.T@adjp)
  gradb=(adj[idx]*p[:,None,:]+X[idx]*adjx[:,None,:]).sum(2)
  gl=b*(gradb-(b*gradb).sum(1)[:,None]);return .5*(V+T+.01*(q*q).sum()/N),np.r_[gradq.ravel(),gl.ravel()]
 y=np.r_[initq.ravel(),np.zeros(3*N)];d=rng.normal(size=y.size);eps=1e-5
 loss,g=eval(y);np.testing.assert_allclose((eval(y+eps*d)[0]-eval(y-eps*d)[0])/(2*eps),g@d,atol=1e-7)
 opt=minimize(eval,y,jac=True,method='L-BFGS-B',bounds=[(-1.5,1.5)]*(3*N)+[(-1.5,1.5)]*(3*N),options={'maxiter':500,'ftol':1e-13,'maxcor':8})
 V,T,q,b=eval(opt.x,True);u=unit((R[idx]*b[:,:,None]).sum(1));print('fit',opt.nit,eval(y,True)[:2],V,T,opt.message)
 np.savez(root/'fit.npz',q=q,u=u,faces=faces,b=b,baseline=eval(y,True)[:2],fit=[V,T],force_scale=scale**.5)
def run(mode,seed,end):
 z=np.load(root/'fit.npz');q=z['q'].copy();rng=np.random.default_rng(seed+4200)
 u=z['u'] if mode.startswith('hold') else unit(rng.normal(size=(N,3)));start=X if mode.startswith('hold') else R
 if 'encoded' in mode:q=np.load(root/'bridge.npz')['q'].copy()
 if mode=='smoothcode':q=np.load(root/'smooth.npz')['q'].copy()
 if mode=='finecode':q=np.load(root/'fine.npz')['q'].copy()
 if 'null' in mode:q*=0
 eng=setup(start,u,q,seed);xs=[];fs=[];us=[];ts=[];counts=[]
 failure=''
 for i in range(round(end*5)+1):
  st=eng.output();xs.append(st['vertices']);fs.append(st['faces']);us.append(st['positions']);ts.append(.2*i);counts.append(eng.flip_stats()['accepted'])
  if i<round(end*5):
   try:eng.check(eng.lib.fbp_step(20))
   except ValueError as exc:failure=str(exc);break
 np.savez_compressed(root/f'{mode}_{seed}.npz',t=ts,X=xs,F=fs,u=us,flips=counts,failure=failure,fit_revision='closed-cropped-v2')
if __name__=='__main__':
 if sys.argv[1]=='fit':fit()
 else:run(sys.argv[1],int(sys.argv[2]),float(sys.argv[3]))
