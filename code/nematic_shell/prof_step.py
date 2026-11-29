import time, numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from shellmodel import Shell, gram, dihedral, matpow_gram
geo=np.load('sphere_map.npz'); Xh,F,S=geo['X'],geo['F'],geo['S']; mat=np.load('material_full_target.npz')
z=np.load('release_full_r10_h02.npz'); X=z['X'][-1]; t=z['t'][-1]
sh=Shell(S,F,mat['Gbar'],mat['thbar'],h=0.02,pe=0.1); sh.calibrate_bending(S/np.linalg.norm(S,axis=1).mean()); sh.Vstar=float(mat['Vstar'])
a=t/10; sh.set_rest(matpow_gram(gram(S,F),mat['Gbar'],a),(1-a)*dihedral(S,sh.H)+a*mat['thbar']); sh.set_kb()
M=np.repeat(sh.mass,3); dt=0.07; D=M/dt; Y=X.copy()
phi=lambda Z: sh.energy(Z)+0.5*(D*((Z-X).ravel())**2).sum(); val=phi(Y)
for it in range(12):
    t0=time.time(); E,g,V=sh.energy(Y,True); r=g+D*(Y-X).ravel(); t1=time.time()
    for proj in (False,True):
        Hm=sh.hessian(Y,project=proj); t2=time.time(); K=(Hm+diags(D)).tocsc(); lu=splu(K,permc_spec='MMD_AT_PLUS_A'); t3=time.time(); zz=lu.solve(-r)
        if r@zz<0: break
    s=1.
    while phi(Y+s*zz.reshape(-1,3))>val+1e-4*s*(r@zz): s*=.5
    Y=Y+s*zz.reshape(-1,3); val=phi(Y)
    print(it,f'|r| {np.linalg.norm(r):.2e} proj {proj} step {s:g} | energy {t1-t0:.3f}s hess {t2-t1:.3f}s splu {t3-t2:.3f}s',flush=True)
    if np.linalg.norm(r)<1e-9: break
