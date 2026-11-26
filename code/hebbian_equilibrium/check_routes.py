"""Validate routes.build against the engine (pair law 4) on the 5,120-face target."""
import time
import numpy as np
from common import *
from routes import build

u = np.load('archived_fit_u.npz')['u']; Q = np.load('archived_fit_q.npz')['q']
t0 = time.time(); B = build(X, R, F, u); print('build %.1fs, pairs %d, nnz %d' % (time.time() - t0, len(B['d']), B['At'].nnz))
phi = (J / len(u)) * (Q @ Q.T); w = phi[B['I'], B['J']]
o1 = engine(X, u, Q).output(); o0 = engine(X, u).output()
eng = np.array(o1['gradX']) - np.array(o0['gradX'])
mine = (B['At'].T @ w).reshape(-1, 3)
print('vertex pair gradient: engine RMS %.5f, mine RMS %.5f, max abs diff %.2e' % (rms(eng), rms(mine), np.abs(eng - mine).max()))
print('particle positions vs engine physical: max diff %.2e' % np.abs(B['x'] - np.array(o1['physical'])).max())
pg = np.zeros((len(u), 3)); np.add.at(pg, B['I'], w[:, None] * B['Pi']); np.add.at(pg, B['J'], w[:, None] * B['Pj'])
gu = np.array(o1['gradU']); print('engine gradU shape', gu.shape)
print('pair energy mine %.6f' % (w * B['d']).sum(), ' engine stats', np.round(o1['stats'][5:9], 6), 'no-charge stats', np.round(o0['stats'][5:9], 6))
np.save('check_pg.npy', pg)
diff = np.linalg.norm(eng - mine, axis=1)
print('vertices with diff >1e-8: %d, >1e-4: %d, >1e-2: %d of %d' % ((diff > 1e-8).sum(), (diff > 1e-4).sum(), (diff > 1e-2).sum(), len(diff)))
fn = np.cross(X[F[B['face'], 1]] - X[F[B['face'], 0]], X[F[B['face'], 2]] - X[F[B['face'], 0]]); fn /= np.linalg.norm(fn, axis=1)[:, None]
pt = pg - (pg * fn).sum(1)[:, None] * fn
for name, cand in (('raw', pg), ('tangential', pt)):
    print(f'particle gradient {name}: max |engine-mine| {np.abs(gu - cand).max():.2e}, engine RMS {rms(gu):.4f}, mine RMS {rms(cand):.4f}')
def jac(i):
    f = B['face'][i]; M = np.linalg.inv(R[F[f]].T); Xf = X[F[f]]
    def xof(uu):
        l = M @ uu; l = l / l.sum(); return l @ Xf
    h = 1e-7; return np.stack([(xof(u[i] + h * e) - xof(u[i] - h * e)) / (2 * h) for e in np.eye(3)], 1)
gm = np.array([jac(i).T @ pg[i] for i in range(len(u))])
print('particle gradient via chart Jacobian: max |engine-mine| %.2e, RMS engine %.4f mine %.4f' % (np.abs(gu - gm).max(), rms(gu), rms(gm)))
