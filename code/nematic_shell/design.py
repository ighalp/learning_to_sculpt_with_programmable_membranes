"""Nematic programs for the closed shell, defined on the sphere reference of sphere_map.npz.

Per face t, the map from the sphere triangle to the head triangle has singular values s1 >= s2 and right singular
vectors n, m in the sphere tangent plane. A nematic elastomer with director n_t and spontaneous stretches
lam_par (along n) and lam_perp (across n) realizes the metric gbar = lam_par^2 n n^T + lam_perp^2 m m^T.
Programs (metric part):
  full     lam_par = s1, lam_perp = s2 per face (director and both stretches patterned): the head metric exactly.
  ratio    director patterned, lam_par / lam_perp fixed at the best constant ratio, the isotropic factor patterned
           (patterned director plus patterned swelling).
  aharoni  director patterned, lam_par = lam, lam_perp = lam^-nu both constant (Aharoni et al. 2018), fitted in
           log space; on this registration only (no re-registration).
Curvature part: rest dihedral angles of the head ('target'), or the dihedral angles of the realized metric's
sphere ('none'; flat-sheet zero reference is meaningless for a closed shell, so 'none' keeps the sphere's angles).
Usage: python design.py
"""
import numpy as np
from shellmodel import here, gram, hinges, dihedral

geo = np.load(here / 'sphere_map.npz'); X, F, S = geo['X'], geo['F'], geo['S']
H = hinges(np.ascontiguousarray(F, np.int32))


def frames(P):
    e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]
    u = e1 / np.linalg.norm(e1, axis=1)[:, None]; n = np.cross(e1, e2); n /= np.linalg.norm(n, axis=1)[:, None]
    v = np.cross(n, u)
    Pm = np.stack([np.stack([(e1 * u).sum(1), (e2 * u).sum(1)], 1), np.stack([(e1 * v).sum(1), (e2 * v).sum(1)], 1)], 1)
    return Pm                                    # rows: frame components, columns: edges


Ps, Px = frames(S), frames(X)
Fd = Px @ np.linalg.inv(Ps)                      # sphere tangent frame -> head tangent frame
U, s, Vt = np.linalg.svd(Fd)                     # Fd = U diag(s) Vt; director n = Vt[:, 0] in the sphere frame
n = Vt[:, 0]; m = Vt[:, 1]
A = 0.5 * np.abs(np.linalg.det(Px)); w = A / A.sum()
th_head = dihedral(X, H); th_sph = dihedral(S, H); Vstar = (X[F[:, 0]] * np.cross(X[F[:, 1]], X[F[:, 2]])).sum() / 6


def metric_gram(l1, l2):
    g = (l1 ** 2)[:, None, None] * n[:, :, None] * n[:, None, :] + (l2 ** 2)[:, None, None] * m[:, :, None] * m[:, None, :]
    G = Ps.transpose(0, 2, 1) @ g @ Ps
    return np.stack([G[:, 0, 0], G[:, 0, 1], G[:, 1, 1]], 1)


ls1, ls2 = np.log(s[:, 0]), np.log(s[:, 1])
progs = {'full': (s[:, 0], s[:, 1])}
r = w @ (ls1 - ls2); c = ls1 + ls2                                     # constant anisotropy, patterned swelling
progs['ratio'] = (np.exp(0.5 * (c + r)), np.exp(0.5 * (c - r)))
# aharoni: lam_par = lam (contraction or extension along n), lam_perp = lam^-nu: least squares in log space
best = None
for nu in np.linspace(0.0, 2.0, 201):
    # minimize sum w [(ls1 - L)^2 + (ls2 + nu L)^2] over L = log lam
    L = (w @ (ls1 - nu * ls2)) / (1 + nu * nu)
    res = w @ ((ls1 - L) ** 2 + (ls2 + nu * L) ** 2)
    if best is None or res < best[0]:
        best = (res, nu, L)
res, nu, L = best
progs['aharoni'] = (np.full(len(F), np.exp(L)), np.full(len(F), np.exp(-nu * L)))
q = lambda v: ' '.join(f'{np.quantile(v, p):.3f}' for p in (0, .01, .05, .5, .95, .99, 1))
print(f'head area {A.sum():.4f}, volume {Vstar:.4f}; stretch quantiles (0,1,5,50,95,99,100%): lam_par {q(s[:, 0])}; lam_perp {q(s[:, 1])}')
print(f'fraction of head area with lam_par > 2: {w @ (s[:, 0] > 2):.3f}, lam_perp < 0.5: {w @ (s[:, 1] < 0.5):.3f}')
for name, (l1, l2) in progs.items():
    mis = np.sqrt(w @ ((np.log(l1) - ls1) ** 2 + (np.log(l2) - ls2) ** 2))
    for curv, th in (('target', th_head), ('sphere', th_sph)):
        out = here / f'material_{name}_{curv}.npz'
        np.savez_compressed(out, Gbar=metric_gram(l1, l2), thbar=th, Vstar=Vstar, lam_par=l1, lam_perp=l2, director=n)
    extra = f' (nu {nu:.2f}, lam {np.exp(L):.3f}, lam^-nu {np.exp(-nu * L):.3f})' if name == 'aharoni' else ''
    print(f'{name}: rms log-metric misfit to the head {mis:.4f}{extra}')
