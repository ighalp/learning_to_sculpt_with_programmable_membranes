"""Generate a joint trajectory with a fitted finite-step reverse model."""
import argparse
import pickle
import numpy as np
from experiment import chain
from forward import R,U,P,unit,root

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior',choices=['empirical','sphere'],default='empirical')
    parser.add_argument('--seed',type=int,default=9071)
    parser.add_argument('--output',default='retrieved.npz')
    args=parser.parse_args()
    rng=np.random.default_rng(args.seed)
    training_index=-1
    if args.prior=='empirical':
        # Preserve the whole terminal tuple, including its cross-correlations.
        with np.load(root/'terminal_bank.npz') as bank:
            training_index=int(rng.integers(len(bank['X'])))
            start=tuple(bank[key][training_index].copy() for key in ('X','u','e'))
    else:
        start=(R.copy(),unit(rng.normal(size=U.shape)),np.zeros(len(P),bool))
    # Load only the locally trained or supplied trusted model.
    with open(root/'model.pkl','rb') as stream:
        model=pickle.load(stream)
    seq=chain(model,start,int(rng.integers(2**31)))
    np.savez_compressed(args.output,**seq,prior=args.prior,training_index=training_index)
    print(f"Saved {len(seq['X'])} joint states to {args.output}.")
if __name__=='__main__':
    main()
