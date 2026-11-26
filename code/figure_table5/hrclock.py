import sys,time,pickle
from pathlib import Path
sys.path.insert(0,str(Path('improved/high1000').resolve()))
from benchmark import *
t=time.perf_counter();mod=pickle.load(open(root/'model.pkl','rb'));print('read',time.perf_counter()-t,flush=True)
for seed in [2024,2025]:
 st=(R,unit(np.random.default_rng(517+seed).normal(size=U.shape)),np.zeros(len(P),bool));t=time.perf_counter();seq=chain(mod,st,518+seed);print('reverse',seed,time.perf_counter()-t,flush=True)
t=time.perf_counter();paths=load(range(2000,2024));print('load paths',time.perf_counter()-t,flush=True);t=time.perf_counter();mod=fit(paths);print('fit',time.perf_counter()-t,flush=True)
