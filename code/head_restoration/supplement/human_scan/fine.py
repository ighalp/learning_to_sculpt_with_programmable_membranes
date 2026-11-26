"""Fit 400 feature vectors to the measured outer radial scan, with dense frontal sampling."""
from geometry import glb,subdiv,root
from physical import unit,ptr,R,F,N
from scipy.spatial import ConvexHull
import numpy as np,ctypes,subprocess
def sample(d):
 lib=root/'rays.so'
 if not lib.exists():subprocess.run(['c++','-O3','-shared','-fPIC',str(root/'scan_rays.cpp'),'-o',str(lib)],check=True)
 fn=ctypes.CDLL(str(lib)).sample;v,f=glb();g=np.load(root/'target.npz');tri=np.ascontiguousarray((v-g['center'])[f]);d=np.ascontiguousarray(d);out=np.zeros(len(d))
 fn(len(d),ptr(d),len(f),ptr(tri),ptr(out));assert np.isfinite(out).all();return out*float(g['scale'])
def weights(d,qdir):
 f=ConvexHull(qdir).simplices;inv=np.linalg.inv(qdir[f].transpose(0,2,1));ret=[]
 for sub in np.array_split(d,max(1,len(d)//100)):
  w=np.einsum('fij,nj->nfi',inv,sub);ix=np.argmax(w.min(2),axis=1);w=w[np.arange(len(sub)),ix];assert w.min()>-1e-7
  a=np.zeros((len(sub),len(qdir)));a[np.arange(len(sub))[:,None],f[ix]]=w;ret.append(a)
 return np.vstack(ret)
def main():
 ref,faces=subdiv(*subdiv(R,F));ref=unit(ref+[0,0,.48]);target=sample(ref)
 i=np.arange(N);y=1-2*(i+.5)/N;a=i*np.pi*(3-np.sqrt(5));qdir=unit(np.c_[np.cos(a)*np.sqrt(1-y*y),y,np.sin(a)*np.sqrt(1-y*y)]+[0,0,.65])
 mat=weights(ref,qdir);y0=1/sample(qdir);y=np.linalg.solve(mat.T@mat+.1*np.eye(N),mat.T@(1/target)+.1*y0);q=qdir/y[:,None]
 pred=1/(mat@y);rng=np.random.default_rng(901);test=unit(rng.normal(size=(2000,3)));truth=sample(test);held=1/(weights(test,qdir)@y)
 front=test[:,2]>.60
 print('held-out radial error',np.sqrt(np.mean((held-truth)**2)), 'front',np.sqrt(np.mean((held[front]-truth[front])**2)),'sphere',np.sqrt(np.mean((1-truth)**2)))
 np.savez(root/'fine.npz',dirs=ref,F=faces,scan=target,pred=pred,q=q,test=test,test_truth=truth,test_pred=held)
if __name__=='__main__':main()
