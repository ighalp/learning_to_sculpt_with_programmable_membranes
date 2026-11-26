"""Symmetric area-weighted RMS against the cropped and capped scan."""
from pathlib import Path
import csv,sys
import numpy as np
here=Path(__file__).resolve().parent
helpers=here/'surface_tools'
if not helpers.exists():helpers=here.parent/'atlas'
sys.path.insert(0,str(helpers))
from full_score import sample,distances,locator
z=np.load(helpers/'scan.npz');scan=locator(z['v'],z['f']);p,_=sample(z['v'],z['f'],50000,710)
folder=here/'solver';F=np.load(folder/'target.npz')['F']
with open(here/'surface.csv','w') as fp:
 w=csv.writer(fp);w.writerow(['group','trial','full_surface_rms'])
 for group,pattern in [('held-out forward','data/{}'),('matched terminal','matched_{}'),('fresh sphere','sample{}'),('empirical prior','empirical_{}')]:
  for i in range(8):
   forward=group=='held-out forward';seq=np.load(folder/(pattern.format(2024+i if forward else i)+'.npz'));k=0 if forward else -1;assert not seq['e'][k].any()
   x=seq['X'][k];q,_=sample(x,F,50000,920);a=distances(p,locator(x,F));b=distances(q,scan)
   w.writerow([group,i,((a@a+b@b)/(2*len(a)))**.5])
