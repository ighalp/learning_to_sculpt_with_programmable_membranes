"""Sample a new joint 1,000-particle restoration from a fresh sphere."""
import argparse,sys,pickle
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=601);p.add_argument('--output',default='retrieved.npz');args=p.parse_args()
base=Path(__file__).resolve().parent/'high1000';sys.path.insert(0,str(base))
from benchmark import chain,R,U,P,unit
rng=np.random.default_rng(args.seed)
with (base/'model.pkl').open('rb') as f:model=pickle.load(f)
seq=chain(model,(R,unit(rng.normal(size=U.shape)),np.zeros(len(P),bool)),args.seed+1);np.savez_compressed(args.output,**seq);print(args.output)
