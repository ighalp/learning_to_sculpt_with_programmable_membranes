"""Patch-specific activation schedule (staged annealing) fitted to a reference path of real surfaces.

Reference path: the heating trajectory of release_HEAT.npz, in which the designed shell, started at the head,
relaxes as its programme is switched off; every state is a self-avoiding embedded surface. Read backwards it is a
cooling path from the sphere to the head.
Each face keeps its fixed director and stretches (log-metric L_t relative to the sphere, final value L_t^1) and
receives its own onset: a_t(s) = clip((s - s0_t) / w, 0, 1), s the global cooling progress, w a common width. Along
the reference path the face's own progress is f_t = <L_t(X), L_t^1> / |L_t^1|^2; s is the area-weighted mean of
f_t (shape-based progress). s0_t minimizes sum_k (a_t(s_k) - f_t(k))^2; w is chosen among a few values, w = 1 with
s0 = 0 being the uniform ramp. Hinges whose rest angle changes by more than 0.05 rad get their own onsets from
the dihedral progress; the others take the mean onset of their two faces.
Reported: rms log-metric distance between the staged programme and the reference path, compared with the
uniform ramp, and the part of the path that no fixed-director schedule can follow (the component of L_t(X)
orthogonal to L_t^1, which includes the rotation of the stretch axes).
Usage: python staging.py HEAT_TAG MATERIAL.npz OUT.npz
"""
import sys
import numpy as np
from shellmodel import here, gram, dihedral, hinges

tag, matf, outf = sys.argv[1], sys.argv[2], sys.argv[3]
geo = np.load(here / 'sphere_map.npz'); Xh, F, S = geo['X'], np.ascontiguousarray(geo['F'], np.int32), geo['S']
H = hinges(F); mat = np.load(here / matf)
z = np.load(here / f'release_{tag}.npz'); Xs = list(z['X'])
path = [S] + Xs[::-1] + [Xh]                       # the heating run read backwards as cooling: sphere, ..., head


def logmet(G, Gs):
    """symmetric log of the metric G relative to Gs, in an orthonormal frame of Gs (per face, 2x2)"""
    def m2(g): return np.stack([np.stack([g[:, 0], g[:, 1]], 1), np.stack([g[:, 1], g[:, 2]], 1)], 1)
    L = np.linalg.cholesky(m2(Gs)); Li = np.linalg.inv(L)
    C = Li @ m2(G) @ Li.transpose(0, 2, 1); w, V = np.linalg.eigh(C)
    return V @ (np.log(w)[:, :, None] * V.transpose(0, 2, 1))


Gs = gram(S, F); L1 = logmet(mat['Gbar'], Gs); n1 = (L1 * L1).sum((1, 2))
A = 0.5 * np.linalg.norm(np.cross(Xh[F[:, 1]] - Xh[F[:, 0]], Xh[F[:, 2]] - Xh[F[:, 0]]), axis=1); wA = A / A.sum()
Ls = [logmet(gram(P, F), Gs) for P in path]
f = np.array([(L * L1).sum((1, 2)) / np.maximum(n1, 1e-12) for L in Ls])        # (K, nf)
orth = np.array([np.sqrt(np.maximum(((L - fk[:, None, None] * L1) ** 2).sum((1, 2)), 0)) for L, fk in zip(Ls, f)])
s = np.clip(f @ wA, 0, 1); s[0], s[-1] = 0.0, 1.0
order = np.argsort(s); s, f, orth, Ls = s[order], f[order], orth[order], [Ls[i] for i in order]
print(f'reference path: {len(path)} states; shape progress s from {s[0]:.2f} to {s[-1]:.2f}; '
      f'rms log-metric component that no fixed-director schedule can follow: mean over the path {np.sqrt(wA @ (orth ** 2).mean(0)):.4f}')

s0grid = np.linspace(0, 1, 101)


def fit(fv, w):
    """onsets s0 (per column of fv) minimizing the schedule misfit for width w"""
    best = np.full(fv.shape[1], np.inf); arg = np.zeros(fv.shape[1])
    for s0 in s0grid[s0grid <= 1 - w + 1e-12]:
        a = np.clip((s[:, None] - s0) / w, 0, 1); e = ((a - fv) ** 2).sum(0)
        better = e < best; best[better] = e[better]; arg[better] = s0
    return arg, best


def path_misfit(s0, w):
    a = np.clip((s[:, None] - s0[None, :]) / w, 0, 1)                   # (K, nf)
    d = [np.sqrt(((Lk - a[k][:, None, None] * L1) ** 2).sum((1, 2))) for k, Lk in enumerate(Ls)]
    return np.sqrt(wA @ (np.array(d) ** 2).mean(0))


uni = path_misfit(np.zeros(len(F)), 1.0)
print(f'uniform ramp: rms log-metric distance to the reference path {uni:.4f}')
res = {}
for w in (0.1, 0.2, 0.3, 0.5, 0.7):
    s0, _ = fit(f, w); m = path_misfit(s0, w); res[w] = (m, s0)
    print(f'staged, width {w}: rms distance {m:.4f}; onsets quantiles {np.round(np.quantile(s0, [0, .1, .5, .9, 1]), 2).tolist()}')
wbest = min(res, key=lambda k: res[k][0]); s0f = res[wbest][1]
# hinges
th = np.array([dihedral(P, H) for P in [path[i] for i in order]]); tsph, thead = dihedral(S, H), mat['thbar']
dth = thead - tsph; big = np.abs(dth) > 0.05
g = (th - tsph) / np.where(big, dth, 1.0)
s0h, _ = fit(g[:, big], wbest)
face_of = {}
for t_, fc in enumerate(F):
    for m_ in range(3):
        face_of[(fc[m_], fc[(m_ + 1) % 3])] = t_
fa = np.array([face_of[(i, j)] for i, j, k, l in H]); fb = np.array([face_of[(j, i)] for i, j, k, l in H])
s0e = 0.5 * (s0f[fa] + s0f[fb]); s0e[big] = s0h
print(f'chosen width {wbest}: path misfit {res[wbest][0]:.4f} against {uni:.4f} for the uniform ramp; '
      f'{big.sum()} hinges with their own onsets (quantiles {np.round(np.quantile(s0h, [0, .5, 1]), 2).tolist()})')
np.savez_compressed(here / outf, s0_face=s0f, s0_hinge=s0e, width=wbest, s=s)
