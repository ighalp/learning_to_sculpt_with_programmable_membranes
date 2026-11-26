from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial import cKDTree
from render import unit,root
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

def evaluate(x,f,dirs,truth):
 # Centre at the volume centroid before calculating shape anisotropy.
 a,b,c=x[f].transpose(1,0,2);v=(a*np.cross(b,c)).sum(1);center=(v[:,None]*(a+b+c)).sum(0)/(4*v.sum())
 rad=measure_surface(x,f,dirs);centered=measure_surface(x-center,f,dirs[::4])
 return np.sqrt(np.mean((rad-truth)**2)),centered.std()/centered.mean()
