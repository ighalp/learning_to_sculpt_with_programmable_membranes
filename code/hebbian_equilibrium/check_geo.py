"""Finite-difference check of the geodesic force matrices (small particle set)."""
import numpy as np
from common import *
from geodesics import build, directional
def main():
    u = np.load('archived_fit_u.npz')['u'][:60]
    B = build(X, R, F, u, workers=4)
    print('stats', B['stats'])
    rng = np.random.default_rng(5); v = rng.normal(size=X.shape); v /= np.linalg.norm(v); h = 1e-6
    dp = build(X + h * v, R, F, u, workers=4)['d']; dm = build(X - h * v, R, F, u, workers=4)['d']
    fd = (dp - dm) / (2 * h); an = directional(B, v)
    err = np.abs(fd - an)
    print('vertex derivative: max |fd-analytic| %.2e (scale %.2e); pairs with err>1e-5: %d of %d' % (err.max(), np.abs(an).max(), (err > 1e-5).sum(), len(err)))
    # particle end derivative: move particle 7 along a tangent direction of its pointer vector
    i = 7; t = np.cross(u[i], [0.3, 0.5, 0.8]); t /= np.linalg.norm(t)
    def dd(eps):
        uu = u.copy(); uu[i] = (u[i] + eps * t) / np.linalg.norm(u[i] + eps * t); Bx = build(X, R, F, uu, workers=4); return Bx['d'], Bx['x'][i]
    (d1, x1), (d0, x0) = dd(1e-6), dd(-1e-6)
    dx = (x1 - x0)
    P = np.where(B['I'][:, None] == i, B['Pi'], np.where(B['J'][:, None] == i, B['Pj'], 0))
    an2 = P @ dx; fd2 = d1 - d0; m = (B['I'] == i) | (B['J'] == i)
    print('particle derivative: max |fd-analytic| %.2e (scale %.2e)' % (np.abs(fd2 - an2)[m].max(), np.abs(an2[m]).max()))

if __name__ == '__main__':
    main()
