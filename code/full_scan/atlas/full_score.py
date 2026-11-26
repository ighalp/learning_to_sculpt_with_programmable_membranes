"""Area-sampled point-to-triangle distances in scan coordinates. No post-fit alignment."""
from topology import *
from geometric import decode,unit
import csv
def locator(x,f):
 l=vtk.vtkStaticCellLocator();l.SetDataSet(poly(x,f));l.BuildLocator();return l
def sample(x,f,n,seed):
 rng=np.random.default_rng(seed);a,b,c=x[f].transpose(1,0,2);area=np.linalg.norm(np.cross(b-a,c-a),axis=1);idx=rng.choice(len(f),n,p=area/area.sum());w=rng.dirichlet([1,1,1],n);return (x[f[idx]]*w[:,:,None]).sum(1),idx
def distances(pts,l):
 near=[0.,0.,0.];i=vtk.reference(0);sub=vtk.reference(0);d=vtk.reference(0.);out=[]
 for p in pts:l.FindClosestPoint(p,near,i,sub,d);out.append(float(d))
 return np.sqrt(out)
def occluded(pts,l):
 cell=vtk.vtkGenericCell();ids=vtk.vtkIdList();hits=vtk.vtkPoints();mask=[]
 for p in pts:
  direction=unit(p[None])[0];hits.Reset();ids.Reset();l.IntersectWithLine(p+direction*1e-5,direction*3,1e-9,hits,ids,cell);mask.append(hits.GetNumberOfPoints()>0)
 return np.array(mask)
def shapes():
 z=np.load(base/'scan.npz')
 fine=np.load(base.parent/'improved/supplement/human_scan/fine.npz');d,f=fine['dirs'],fine['F'];old=np.load(base.parent/'improved/supplement/geometric_head/refit1000.npz');yield 'radial geometric',0,d*old['pred'][:,None],f
 for k in [600,1000]:
  p=base/f'code{k}.npz'
  if p.exists():yield f'patch geometric {k}',0,decode(d,np.load(p)),f
 for nv in [1000,2500,4802]:
  p=base/f'meshcode{nv}.npz'
  if p.exists():
   zz=np.load(p);yield 'mesh control '+str(len(zz['X'])),0,zz['X'],zz['F']
 for tag,folder in [('radial joint',base.parent/'improved/high1000'),('patch joint',base/'run')]:
  z=np.load(folder/'target.npz')
  yield tag+' target',0,z['X'],z['F']
  for i in range(8):
   p=folder/(f'sample{i}.npz' if tag.startswith('patch') else f'uniform_{i}.npz')
   if p.exists():
    w=np.load(p);assert not w['e'][-1].any();yield tag,i,w['X'][-1],z['F']
def main():
 z=np.load(base/'scan.npz');x,f=z['v'],z['f'];l=locator(x,f);pts,id=sample(x,f,50000,710);anat=id<int(z['n']);u=unit(pts);hidden=occluded(pts,l)&anat
 ear=(abs(u[:,0])>.85)&(abs(u[:,1])<.36)&(abs(u[:,2])<.5)&anat
 jaw=(u[:,1]<-.42)&(u[:,2]>.18)&anat
 masks=[np.ones(len(pts),bool),anat,ear,jaw,hidden,ear&hidden,jaw&hidden]
 print('counts',list(map(sum,masks)),flush=True)
 with open(base/'scores.csv','w') as fp:
  w=csv.writer(fp);w.writerow(['method','trial','symmetric','scan_to_mesh','mesh_to_scan','RMS_skin','RMS_ear','RMS_jaw','RMS_hidden','RMS_hidden_ear','RMS_hidden_jaw','P95_skin'])
  for name,i,v,faces in shapes():
   test,_=sample(v,faces,50000,920);a=distances(pts,locator(v,faces));b=distances(test,l)
   rms=[np.mean(a[m]**2)**.5 for m in masks];rev=np.mean(b*b)**.5
   w.writerow([name,i,((rms[0]**2+rev**2)/2)**.5,rms[0],rev,*rms[1:],np.quantile(a[anat],.95)]);fp.flush()
if __name__=='__main__':main()
