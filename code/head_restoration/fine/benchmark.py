from reverse_model import *
from forward import Q,H,U
from scipy.special import expit
import csv,json,pickle
def cloudmetric(x,u,e):
 ind=tree.query(u)[1];h=(x*R).sum(1)-1
 # Coupled observables: exposure of particles to elevated sites and their feature-position moment.
 return float(h[ind].mean()-h.mean()),float(np.linalg.norm((u.T@Q)/len(Q))),int(e.sum())
def angular(u,v):return float(np.degrees(np.arccos((unit(u)*unit(v)).sum(1).clip(-1,1))).mean())
def valid(x,e):
 f=faces(e);aa,bb,cc=x[f[:,0]],x[f[:,1]],x[f[:,2]]
 n=np.cross(bb-aa,cc-aa);det=(aa*n).sum(1)
 qual=2*np.sqrt(3)*np.linalg.norm(n,axis=1)/(((bb-aa)**2+(cc-aa)**2-(bb-aa)*(cc-aa)).sum(1))
 return min(det)>1e-9 and min(qual)>.12
def chain(models,start,seed):
 rng=np.random.default_rng(seed);x,u,e=start
 xs=[x];us=[u];es=[e];retries=0
 for m in reversed(models):
  for _ in range(100):
   xx,uu,ee=step(m,x,u,e,rng)
   if valid(xx,ee):break
   retries+=1
  else:raise RuntimeError('reverse produced invalid geometry')
  x,u,e=xx,uu,ee;xs.append(x);us.append(u);es.append(e)
 return dict(X=np.array(xs),u=np.array(us),e=np.array(es),retries=retries)
def measure_surface(x,faces_,directions):
 # Project ray onto nearby triangle planes, testing inclusion by barycentric coordinates.
 a,b,c=x[faces_[:,0]],x[faces_[:,1]],x[faces_[:,2]]
 near=cKDTree(unit((a+b+c)/3)).query(directions,k=18)[1]
 def hits(dd,idx):
  a0=a[idx];b0=b[idx]-a0;c0=c[idx]-a0;nn=np.cross(b0,c0)
  den=(dd[:,None,:]*nn).sum(2);t=(nn*a0).sum(2)/np.where(abs(den)>1e-14,den,np.nan)
  delta=dd[:,None,:]*t[:,:,None]-a0;norm=(nn*nn).sum(2)
  u=(np.cross(delta,c0)*nn).sum(2)/norm;v=(np.cross(b0,delta)*nn).sum(2)/norm
  return np.where((u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(t>0),t,-np.inf).max(1)
 out=hits(directions,near);bad=np.where(~np.isfinite(out))[0]
 for j in bad:out[j]=hits(directions[j:j+1],np.arange(len(a))[None,:])[0]
 assert np.isfinite(out).all()
 return out
def summary():
 train=load(range(2000,2024));test=load(range(2024,2032));models=fit(train)
 with open(root/'model.pkl','wb') as fp:pickle.dump(models,fp)
 rays=np.load(root/'scoring.npz');dirs=rays['directions'];truth=rays['truth'];front=dirs[:,2]>.60
 rms=lambda a:float(np.mean(a*a)**.5)
 def shape(x,e):
  err=measure_surface(x,faces(e),dirs)-truth;return [rms(err),rms(err[front])]
 linkstats=[];stepstats=[];shape_stats=[];joint=[]
 mean0=np.mean([t['X'][0] for t in train],0);zeros=np.zeros(len(P),bool)
 for label,x in [('target mesh',H),('mean only',mean0),('sphere',R)]:shape_stats.append([label,-1,*shape(x,zeros)])
 for i,t in enumerate(test):
  seed=i+2024;rg=np.random.default_rng(517+seed)
  given=(t['X'][-1],t['u'][-1],t['e'][-1]);fresh=(R,unit(rg.normal(size=U.shape)),zeros)
  for label,start in [('terminal',given),('uniform',fresh)]:
   seq=chain(models,start,518+seed)
   if i<3:np.savez_compressed(root/f'{label}_{i}.npz',**seq)
   shape_stats.append([label,seed,*shape(seq['X'][-1],seq['e'][-1])])
   for j in [0,4,8,12,16]:
    joint.append([label,seed,j,*cloudmetric(seq['X'][j],seq['u'][j],seq['e'][j])])
  shape_stats.append(['held-out head',seed,*shape(t['X'][0],t['e'][0])])
  for j in [0,4,8,12,16]:joint.append(['held-out forward',seed,j,*cloudmetric(t['X'][K-j],t['u'][K-j],t['e'][K-j])])
  for k,m in enumerate(models):
   xx=t['X'][k+1];uu=t['u'][k+1];ee=t['e'][k+1];old=t['e'][k];xp,up=predict(m,xx,uu,ee,old)
   stepstats.append([k,seed,rms(xp-t['X'][k]),rms(m['base']-t['X'][k]),angular(up,t['u'][k]),angular(m['pu0'],t['u'][k])])
   p=linkprob(m['L'],xx,uu,ee)
   # Reference frequency of undoing a flip, conditional on time and current bit only.
   ref=np.zeros(len(P))
   for flag in (False,True):
    mask=np.array([u['e'][k+1]==flag for u in train])
    count=np.array([u['e'][k] for u in train])[mask].sum()
    ref[ee==flag]=(count+.5)/(mask.sum()+1)
   if k==0:ref[:]=0
   linkstats.append([k,seed,rms(p-old.astype(float))**2,rms(ref-old.astype(float))**2,int((ee!=old).sum()),float(np.where(ee,1-p,p).sum())])
 for name,headers,rows in [('one_step','k seed x_cond x_uncond angle_cond angle_uncond',stepstats),('links','k seed brier brier_ref observed_changes expected_changes_before_truncation',linkstats),('shapes','source seed whole front',shape_stats),('joint','source seed reverse_step exposure overlap changed_edges',joint)]:
  with open(root/(name+'.csv'),'w') as fp:
   writer=csv.writer(fp);writer.writerow(headers.split());writer.writerows(rows)
 print('one step',np.mean(np.array(stepstats)[:,2:],axis=0));print('links',np.mean(np.array(linkstats)[:,2:],axis=0))
 for name in set(r[0] for r in shape_stats):print(name,np.mean([r[2:] for r in shape_stats if r[0]==name],axis=0))
if __name__=='__main__':summary()
