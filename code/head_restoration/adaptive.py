"""Choose a mesh using training-ray curvature and angular coverage, independently of scoring rays."""
import numpy as np
from scipy.spatial import ConvexHull,cKDTree
z=np.load('supplement/human_scan/fine.npz');d=z['dirs'];h=z['scan'];tree=cKDTree(d)
dist,ix=tree.query(d,k=14);A=np.concatenate([np.ones((len(d),14,1)),(d[ix]-d[:,None])],2)
normal=A.transpose(0,2,1)@A+np.diag([1e-8,1e-6,1e-6,1e-6])
fit=np.linalg.solve(normal,A.transpose(0,2,1)@h[ix][...,None])
res=np.sqrt(np.mean(((A@fit)[:,:,0]-h[ix])**2,axis=1))
weight=1+np.minimum(res/.007,2)
chosen=list(range(642));spacing=cKDTree(d[chosen]).query(d)[0]
while len(chosen)<4802:
 i=np.argmax(spacing*weight);chosen.append(i);spacing=np.minimum(spacing,np.linalg.norm(d-d[i],axis=1))
r=d[chosen];f=ConvexHull(r).simplices.copy();flip=(np.cross(r[f[:,1]]-r[f[:,0]],r[f[:,2]]-r[f[:,0]])*r[f[:,0]]).sum(1)<0;f[flip]=f[flip][:,[0,2,1]]
for case in ['high1000','high400']:
 np.savez(case+'/target.npz',R=r,F=f,X=r*h[chosen,None])
