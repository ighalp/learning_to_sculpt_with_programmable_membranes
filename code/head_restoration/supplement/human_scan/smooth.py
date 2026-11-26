"""Fit a smooth rotation-equivariant inverse-radius decoder using 400 radial charges."""
from fine import root,unit,np
def kernel(d,site,width):
 return np.exp(-np.maximum(0.,1-d@site.T)/width[None,:]**2)
def widths(site):
 c=site@site.T;np.fill_diagonal(c,-1)
 return 1.35*np.sqrt(2*(1-c.max(1)))
def decode(q,d):
 site=unit(q);w=widths(site);K=kernel(site,site,w)
 coef=np.linalg.solve(K,1/np.linalg.norm(q,axis=1)-1)
 return 1/(1+kernel(d,site,w)@coef)
def main():
 z=np.load(root/'fine.npz');d=z['dirs'];site=unit(z['q']);w=widths(site);A=kernel(d,site,w)
 b=np.linalg.solve(A.T@A+.004*np.eye(len(site)),A.T@(1/z['scan']-1))
 inv=1+kernel(site,site,w)@b;assert inv.min()>0;q=site/inv[:,None]
 pred=decode(q,d);test=decode(q,z['test']);assert pred.min()>0 and test.min()>0
 np.savez(root/'smooth.npz',q=q,pred=pred,test_pred=test)
 print('test RMS',np.mean((test-z['test_truth'])**2)**.5)
if __name__=='__main__':main()
