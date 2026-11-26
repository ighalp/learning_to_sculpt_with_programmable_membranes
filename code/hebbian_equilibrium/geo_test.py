import time, numpy as np, potpourri3d as pp3d
from common import *
from routes import charts, build
u = np.load('archived_fit_u.npz')['u']; N = len(u)
face, lam = charts(R, F, u); x = np.einsum('ik,ikd->id', lam, X[F[face]])
# insert particles as vertices: split the (sub)triangle containing each particle into three
V = [*X]; tri = {f: [tuple(F[f])] for f in set(face)}; pv = np.zeros(N, int)
def inside(p, a, b, c):
    n = np.cross(b - a, c - a); A = n @ n
    l1 = np.cross(c - b, p - b) @ n / A; l2 = np.cross(a - c, p - c) @ n / A
    return min(l1, l2, 1 - l1 - l2) >= -1e-12
for i in range(N):
    V.append(x[i]); k = len(V) - 1; pv[i] = k; lst = tri[face[i]]
    for s, (a, b, c) in enumerate(lst):
        if inside(x[i], V[a], V[b], V[c]):
            lst[s:s + 1] = [(a, b, k), (b, c, k), (c, a, k)]; break
    else:
        raise RuntimeError(i)
Fs = [tuple(t) for f in range(len(F)) if f not in tri for t in [F[f]]] + [t for lst in tri.values() for t in lst]
Vs = np.array(V); Fs = np.array(Fs)
print('split mesh', Vs.shape, Fs.shape)
t0 = time.time(); S = pp3d.EdgeFlipGeodesicSolver(Vs, Fs); print('solver init %.2fs' % (time.time() - t0))
B = build(X, R, F, u)
rng = np.random.default_rng(1); sel = rng.choice(len(B['d']), 300, replace=False)
t0 = time.time(); Ls = []; npts = []
paths = []
for p in sel:
    P = S.find_geodesic_path(pv[B['I'][p]], pv[B['J'][p]]); paths.append(P)
    Ls.append(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()); npts.append(len(P))
dt = (time.time() - t0) / len(sel)
print('per path %.2f ms -> all %d pairs %.0f s' % (1e3 * dt, len(B['d']), dt * len(B['d'])))
Ls = np.array(Ls); de = B['d'][sel]
print('geodesic / edge-path length: mean %.4f min %.4f max %.4f; points per path %.1f' % ((Ls / de).mean(), (Ls / de).min(), (Ls / de).max(), np.mean(npts)))
# are interior points on original edges or original vertices?
E = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1), axis=0)
from scipy.spatial import cKDTree
mid = cKDTree((X[E[:, 0]] + X[E[:, 1]]) / 2); vt = cKDTree(X)
on_v = on_e = other = 0
for P in paths:
    for q in P[1:-1]:
        if vt.query(q)[0] < 1e-9: on_v += 1; continue
        cand = mid.query(q, k=8)[1]; a, b = X[E[cand, 0]], X[E[cand, 1]]
        t = ((q - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1); dist = np.linalg.norm(a + t[:, None] * (b - a) - q, axis=1)
        if (dist < 1e-9).any() and (t[dist < 1e-9] > -1e-9).all() and (t[dist < 1e-9] < 1 + 1e-9).all(): on_e += 1
        else: other += 1
print('interior points: on original vertices %d, on original edges %d, elsewhere (inside faces) %d' % (on_v, on_e, other))
