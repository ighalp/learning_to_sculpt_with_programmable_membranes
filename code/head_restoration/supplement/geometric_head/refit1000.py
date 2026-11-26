from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'human_scan'))
from fine import root,unit,sample
import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import solve
from scipy.sparse import coo_matrix
out=Path(__file__).resolve().parent
data=np.load(root/'fine.npz');d=data['dirs'];logr=np.log(data['scan']);sites=[];ws=[];B=np.empty((len(d),1000));res=logr.copy()
# Weight facial detail while retaining representation of the full scanned head.
wt=np.sqrt(1+1.5*np.clip(d[:,2],0,1)**2);yt=wt*logr
tree=cKDTree(d);snap=[];steps=[];ct=0
for width,count in [(.52,35),(.28,65),(.145,95),(.083,100),(.050,75),(.030,30),(.070,140),(.045,180),(.028,180),(.019,100)]:
 candidates=d[::max(1,int(26*(width/.52)**2))];ix=tree.sparse_distance_matrix(cKDTree(candidates),min(2,3.8*width),output_type='coo_matrix')
 D=coo_matrix((np.exp(-ix.data**2/(2*width**2))*wt[ix.row],(ix.row,ix.col)),shape=ix.shape).tocsc()
 norm=np.sqrt(np.asarray(D.power(2).sum(0)).ravel());valid=np.ones(len(candidates),bool)
 for j in range(count):
  corr=np.asarray(D.T@(res*wt)).ravel()/norm;idx=np.argmax(np.where(valid,abs(corr),-1))
  valid[idx]=False;site=candidates[idx];sites.append(site);ws.append(width)
  col=np.exp(-np.maximum(0,1-d@site)/width**2);B[:,ct]=col;ct+=1
  amp=np.dot(res*wt,col*wt)/np.dot(col*wt,col*wt);res-=amp*col
  if (j%24==23 if ct>400 else j%8==7) or j==count-1:
   A=wt[:,None]*B[:,:ct];coef=solve(A.T@A+.00002*np.eye(ct),A.T@yt,assume_a='pos')
   res=logr-B[:,:ct]@coef
   snap.append(np.exp(logr-res));steps.append(ct)
q=np.array(sites)*np.exp(coef[:,None]);w=np.array(ws)
def decode(n):return np.exp(np.exp(-np.maximum(0,1-n@unit(q).T)/w**2)@np.log(np.linalg.norm(q,axis=1)))
pred=decode(d);test=decode(data['test'])
np.testing.assert_allclose(pred,snap[-1],atol=1e-10)
np.savez_compressed(out/'refit1000.npz',q=q,widths=w,pred=pred,test=test,snap=snap,steps=steps)
