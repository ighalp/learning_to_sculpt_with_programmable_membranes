"""Checks of the shell engine: zero energy at the programmed head, gradient and Hessian against finite differences,
timings of the Hessian assembly and of the sparse factorization."""
import time
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from shellmodel import Shell, gram, dihedral
z = np.load('sphere_map.npz'); X, F, S = z['X'], z['F'], z['S']
sh = Shell(S, F, gram(X, F), None if False else np.zeros(1), h=0.02, pe=0.1, Vstar=None)
sh.set_rest(gram(X, F), dihedral(X, sh.H)); sh.calibrate_bending(S / np.linalg.norm(S[0])); sh.Vstar = sh.volume(X)
print('c_b', sh.cb, 'kb median', np.median(sh.kb))
print('energy at the head', sh.energy(X), 'at the sphere', sh.energy(S), 'parts', sh.last_parts)
rng = np.random.default_rng(0)
for name, Y in (('sphere', S), ('head+noise', X + 1e-3 * rng.normal(size=X.shape))):
    E, g, _ = sh.energy(Y, True); v = rng.normal(size=Y.shape); e = 1e-7
    fd = (sh.energy(Y + e * v) - sh.energy(Y - e * v)) / (2 * e)
    Hm = sh.hessian(Y, project=False); hv = Hm @ v.ravel()
    gp = sh.energy(Y + e * v, True)[1]; gm = sh.energy(Y - e * v, True)[1]; c, u = sh.gas_rank1(Y)
    fdh = (gp - gm) / (2 * e)
    # remove the gas Hessian from the FD for the comparison of the shell part
    Vp, gVp = sh.volume(Y), sh.volume_grad(Y).ravel()
    print(f'{name}: grad FD {fd:.8e} analytic {g @ v.ravel():.8e}; Hessian-vector rel. error (shell + gas rank one vs FD) '
          f'{np.linalg.norm(hv + c * u * (u @ v.ravel()) - fdh) / np.linalg.norm(fdh):.2e}')
t0 = time.time(); Hm = sh.hessian(S); t1 = time.time()
K = (Hm + diags(np.repeat(sh.mass, 3) / 0.01)).tocsc(); t2 = time.time(); lu = splu(K, permc_spec='MMD_AT_PLUS_A'); t3 = time.time()
x = lu.solve(np.ones(K.shape[0])); t4 = time.time()
print(f'Hessian {t1 - t0:.3f}s, csc {t2 - t1:.3f}s, splu {t3 - t2:.3f}s, solve {t4 - t3:.3f}s, nnz {Hm.nnz}')
