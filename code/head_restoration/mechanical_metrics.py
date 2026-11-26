import sys,csv
from pathlib import Path
sys.path.insert(0,str(Path('high1000').resolve()))
from benchmark import measure_surface,np
d=np.load('fine/scoring.npz');u,t=d['directions'],d['truth'];masks=[np.ones(len(t),bool),u[:,2]>.6,(abs(u[:,0])>.85)&(abs(u[:,1])<.36)&(abs(u[:,2])<.5),(u[:,1]<-.42)&(u[:,2]>.18)]
def err(x,f):
 dr=measure_surface(x,f,u)-t;return [np.mean(dr[m]**2)**.5 for m in masks]
with open('mechanical.csv','w') as out:
 w=csv.writer(out);w.writerow(['test','N','parameter','seed','time','whole','front','ear','jaw','rejections_before','rejections_total'])
 for group in ['releases','longlaw']:
  for p in sorted(Path(group).glob('*.npz')):
   n,param,seed=p.stem.split('_');z=np.load(p)
   idx=1 if group=='longlaw' else len(z['X'])-1
   if group=='releases' and idx<4:print('early',p,idx,z['err'])
   rejected=z.get('rejections',np.array([]))
   w.writerow([group,n,param,seed,.1*idx,*err(z['X'][idx],z['F'][idx]),sum(rejected[:50]),sum(rejected)])
