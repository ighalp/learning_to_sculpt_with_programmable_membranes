import sys,glob,csv,pickle
from pathlib import Path
import numpy as np
folder=Path(sys.argv[1] if len(sys.argv)>1 else 'high1000').resolve()
sys.path.insert(0,str(folder))
from benchmark import chain,measure_surface,faces,R,U,P,unit
d=np.load('fine/scoring.npz');dirs,truth=d['directions'],d['truth']
ear=(abs(dirs[:,0])>.85)&(abs(dirs[:,1])<.36)&(abs(dirs[:,2])<.5)
jaw=(dirs[:,1]<-.42)&(dirs[:,2]>.18);masks=[np.ones(len(dirs),bool),dirs[:,2]>.6,ear,jaw]
def score(err):return [np.mean(err[m]**2)**.5 for m in masks]
rows=[]
def report(name,values):rows.append([name,*np.mean(values,axis=0)])
if folder.name=='fine':
 for n in [400,1000]:
  qfile='supplement/geometric_head/refit'+('1000' if n==1000 else '')+'.npz';z=np.load(qfile);q=z['q'];w=z['widths']
  radius=np.concatenate([np.exp(np.exp(-np.maximum(0,1-x@unit(q).T)/w**2)@np.log(np.linalg.norm(q,axis=1))) for x in np.array_split(dirs,20)])
  report('geom'+str(n),[score(radius-truth)])
w=np.load(folder/'target.npz');report('mesh',[score(measure_surface(w['X'],w['F'],dirs)-truth)])
model=pickle.load(open(folder/'model.pkl','rb'));values=[]
for i in range(8):
 seed=2024+i;rg=np.random.default_rng(517+seed);start=(R,unit(rg.normal(size=U.shape)),np.zeros(len(P),bool));seq=chain(model,start,518+seed)
 values.append(score(measure_surface(seq['X'][-1],faces(seq['e'][-1]),dirs)-truth))
report('joint',values)
with open(folder/'regions.csv','w') as fp:wr=csv.writer(fp);wr.writerow(['method','whole','front','lateral ear window','lower anterior jaw window']);wr.writerows(rows)
print(rows)
