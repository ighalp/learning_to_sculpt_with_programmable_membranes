"""Fit and sample a time-indexed conditional law of complete preceding states."""
from forward import R,F,P,K,root,unit
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit
from scipy.optimize import minimize,brentq
tree=cKDTree(R); a,b,c,d=P[:,:4].T
def faces(link):
 f=F.copy()
 for ia,ib,ic,id,fi,fj in P[link]:
  f[fi]=[ic,id,ia];f[fj]=[id,ic,ib]
 n=np.cross(R[f[:,1]]-R[f[:,0]],R[f[:,2]]-R[f[:,0]])
 flip=(n*R[f[:,0]]).sum(1)<0
 f[flip]=f[flip][:,[0,2,1]];return f
def load(seeds):
 return [dict(np.load(root/'data'/f'{s}.npz')) for s in seeds]
def occ(u):return np.minimum(np.bincount(tree.query(u)[1],minlength=len(R)),8)
def edgefeat(x,u,link):
 l0=np.linalg.norm(x[a]-x[b],axis=1);l1=np.linalg.norm(x[c]-x[d],axis=1)
 count=occ(u);h=(x*R).sum(1)-1;v=np.c_[np.ones(len(P)),link,l1-l0,h[P[:,:4]].mean(1),count[P[:,:4]].mean(1)]
 return np.c_[v,link[:,None]*v[:,2:]]
def logit(X,y):
 # Standardization keeps ridge penalty comparable across geometric features.
 m=X.mean(0);m[0]=0;s=X.std(0);s[s<1e-7]=1;s[0]=1;A=(X-m)/s
 def fn(w):
  z=A@w;return np.logaddexp(0,z).sum()-y@z+.5*w@w,A.T@(expit(z)-y)+w
 return m,s,minimize(fn,np.zeros(A.shape[1]),jac=True,method='L-BFGS-B').x
def linkprob(model,x,u,link):
 if model is None:return np.zeros(len(P))
 m,s,w=model;return expit(((edgefeat(x,u,link)-m)/s)@w)
def linkdraw(prob,now,rng,k):
 # Condition the product law on the known maximum number of changes per step.
 for _ in range(10000):
  old=rng.random(len(prob))<prob
  if np.count_nonzero(old!=now)<=8 and old.sum()<=8*k:return old
 raise RuntimeError('link rejection exhausted')
def features(x,u,e,old,mx,mu):
 dx=x-mx;du=u-mu
 ind=tree.query(u)[1];count=occ(u)
 on=np.zeros(len(R));on[P[:,:4].ravel()]=np.repeat(old.astype(float),4)
 change=np.zeros(len(R));change[P[:,:4].ravel()]=np.repeat(old.astype(float)-e.astype(float),4)
 pair=np.zeros_like(R);np.add.at(pair,ind,du)
 # Per-component shared regressions in a registered material chart.
 vx=np.stack([dx,(dx*R).sum(1)[:,None]*R,count[:,None]*R,on[:,None]*R,change[:,None]*R,pair],-1)
 pu=np.stack([u,mu,dx[ind],on[ind,None]*u,count[ind,None]*u],-1)
 return vx,pu
def fitlin(A,y):
 A=A.reshape(-1,A.shape[-1]);y=y.ravel();s=np.sqrt((A*A).mean(0)).clip(1e-6)
 B=A/s;return np.linalg.solve(B.T@B+len(B)*.0005*np.eye(len(s)),B.T@y)/s
def vmfk(r):
 if r<1e-5:return 1e-5
 return brentq(lambda k:1/np.tanh(k)-1/k-min(r,.99999),1e-6,2e5)
def vmf(m,k,rng):
 axis=unit(m);v=rng.random(len(axis));c=1+np.log(v+(1-v)*np.exp(-2*k))/k
 t=rng.normal(size=m.shape);t=unit(t-(t*axis).sum(1)[:,None]*axis)
 return c[:,None]*axis+np.sqrt(np.maximum(0,1-c*c))[:,None]*t
def fit(paths):
 models=[]
 for k in range(K):
  x,u,old=[np.stack([p[key][k] for p in paths]) for key in ('X','u','e')]
  xp,up,e=[np.stack([p[key][k+1] for p in paths]) for key in ('X','u','e')]
  mx=xp.mean(0);mu=up.mean(0);base=x.mean(0);pu0=u.mean(0)
  blocks=[features(xx,uu,ee,oo,mx,mu) for xx,uu,ee,oo in zip(xp,up,e,old)]
  vx=np.stack([q[0] for q in blocks]);pu=np.stack([q[1] for q in blocks]);offset=vx.mean(0)
  w=fitlin(vx-offset,x-base)
  # Include the earlier time's label-wise center as a directional predictor.
  pu=np.concatenate([pu,np.broadcast_to(pu0[...,None],pu.shape[:-1]+(1,))],axis=-1)
  wu=fitlin(pu,u);unitpred=unit(pu@wu);concentration=vmfk((unitpred*u).sum(-1).mean())
  residual=x-base-(vx-offset)@w
  lm=None if k==0 else logit(np.concatenate([edgefeat(xx,uu,ee) for xx,uu,ee in zip(xp,up,e)]),old.ravel().astype(float))
  models.append(dict(k=k,mx=mx,mu=mu,base=base,pu0=pu0,offset=offset,w=w,wu=wu,kappa=concentration,L=lm,res=residual.reshape(len(paths),-1),sd=np.sqrt((residual**2).mean(0)).clip(.0001)))
 return models
def predict(m,x,u,e,old):
 vx,pu=features(x,u,e,old,m['mx'],m['mu']);pu=np.concatenate([pu,m['pu0'][...,None]],axis=-1)
 return m['base']+(vx-m['offset'])@m['w'],unit(pu@m['wu'])
def step(m,x,u,e,rng):
 old=linkdraw(linkprob(m['L'],x,u,e),e,rng,m['k']);xhat,uhat=predict(m,x,u,e,old)
 A=m['res'];z=(rng.normal(size=len(A))@A).reshape(x.shape)/np.sqrt(len(A))
 xhat=xhat+.8*z+.6*m['sd']*rng.normal(size=x.shape)
 if m['k']==0:
  # Initial preparations vary only along each fixed reference direction.
  # The training mean estimates the common affine offset from examples.
  delta=xhat-m['base']
  xhat=m['base']+(delta*R).sum(axis=1,keepdims=True)*R
 return xhat,vmf(uhat,m['kappa'],rng),old
