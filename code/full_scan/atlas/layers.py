from full_score import *
from collections import defaultdict
def raydepth(l,d):
 cell=vtk.vtkGenericCell();ids=vtk.vtkIdList();hits=vtk.vtkPoints();out=[]
 for direction in d:
  hits.Reset();ids.Reset();l.IntersectWithLine([0,0,0],direction*3,1e-9,hits,ids,cell)
  t=sorted(np.dot(hits.GetPoint(i),direction) for i in range(hits.GetNumberOfPoints()))
  out.append(np.array([u for j,u in enumerate(t) if j==0 or u-t[j-1]>1e-6]))
 return out
if __name__=='__main__':
 z=np.load(base/'scan.npz');u=np.load(base.parent/'improved/fine/scoring.npz')['directions'];target=raydepth(locator(z['v'],z['f']),u);truth=np.array([len(t) for t in target])
 with open(base/'layers.csv','w') as fp:
  w=csv.writer(fp);w.writerow(['method','trial','region','tp','fp','fn','tn','recall','precision'])
  for name,i,x,f in shapes():
   pred=np.array([len(t) for t in raydepth(locator(x,f),u)])>1
   for region,mask in [('all',np.ones(len(u),bool)),('ear',(abs(u[:,0])>.85)&(abs(u[:,1])<.36)&(abs(u[:,2])<.5)),('jaw',(u[:,1]<-.42)&(u[:,2]>.18))]:
    t=(truth>1)&mask;a=(pred&t).sum();b=(pred&mask&~t).sum();c=(~pred&t).sum();w.writerow([name,i,region,a,b,c,mask.sum()-a-b-c,a/max(1,a+c),a/max(1,a+b)])
   fp.flush()
