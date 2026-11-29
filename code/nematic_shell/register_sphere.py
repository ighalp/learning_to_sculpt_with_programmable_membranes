"""Low-distortion registration of the head mesh on a sphere (the stress-free reference state of the shell).

The head mesh headmesh9600.npz carries a sphere embedding R whose triangles would have to stretch by up to 250x
to reach the head. We minimize the area-weighted symmetric Dirichlet energy
    E = sum_t A_t [ tr(G_t^-1 S_t) + tr(S_t^-1 G_t) ] / 2 - 2 A_head,
with G_t the head edge Gram matrix and S_t the sphere edge Gram matrix of face t. E is zero only for an isometry
and diverges when a sphere triangle collapses, so a line search that also rejects orientation flips keeps the map
injective. An orientation barrier A_t (|c_t| / (c_t . n_t) - 1), with c_t the face normal and n_t the unit direction of the
face centroid, vanishes for small tangent triangles and diverges before a face turns inside out (three points on a
sphere are never collinear, so the Gram barrier alone does not prevent flips through great-circle slivers).
The sphere radius makes its area equal to the head area. Riemannian L-BFGS: tangent projection,
radial retraction. Usage: python register_sphere.py [MAX_IT] [SOURCE.npz] [OUT.npz]
Writes sphere_map.npz (X head, F, S sphere positions, rho radius).
"""
import sys, time
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
src = Path(sys.argv[2]) if len(sys.argv) > 2 else here.parent / 'hebbian_equilibrium' / 'headmesh9600.npz'
out = sys.argv[3] if len(sys.argv) > 3 else 'sphere_map.npz'
z = np.load(src); X, F, R0 = z['X'].astype(float), z['F'], z['R'].astype(float)
maxit = int(sys.argv[1]) if len(sys.argv) > 1 else 20000


def gram(P):
    e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]
    return e1, e2, np.stack([(e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)], 1)


def inv2(g):
    d = g[:, 0] * g[:, 2] - g[:, 1] ** 2
    return np.stack([g[:, 2] / d, -g[:, 1] / d, g[:, 0] / d], 1), d


_, _, GX = gram(X); GXi, dGX = inv2(GX); AX = 0.5 * np.sqrt(dGX); Ahead = AX.sum()
rho = np.sqrt(Ahead / (4 * np.pi))


def tr(a, b):          # tr(a b) for symmetric 2x2 stored as (11, 12, 22)
    return a[:, 0] * b[:, 0] + 2 * a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2]


def energy(S, grad=False):
    e1, e2, GS = gram(S); GSi, dGS = inv2(GS)
    if (dGS <= 0).any():
        return np.inf, None
    E = 0.5 * (AX * (tr(GXi, GS) + tr(GSi, GX))).sum() - 2 * Ahead
    c = np.cross(e1, e2); m = S[F[:, 0]] + S[F[:, 1]] + S[F[:, 2]]
    s_ = (c * m).sum(1) / np.linalg.norm(m, axis=1)
    if (s_ <= 0).any():
        return np.inf, None
    E += (AX * (np.linalg.norm(c, axis=1) / s_ - 1)).sum()
    if not grad:
        return E, None
    # dE/dE_s = A [E_s GX^-1 - E_s GS^-1 GX GS^-1]  (E_s = [e1 e2], 3x2)
    M = GSi; P = np.stack([M[:, 0] * GX[:, 0] + M[:, 1] * GX[:, 1], M[:, 0] * GX[:, 1] + M[:, 1] * GX[:, 2],
                           M[:, 1] * GX[:, 0] + M[:, 2] * GX[:, 1], M[:, 1] * GX[:, 1] + M[:, 2] * GX[:, 2]], 1)  # GS^-1 GX (full 2x2)
    Q11 = P[:, 0] * M[:, 0] + P[:, 1] * M[:, 1]; Q12 = P[:, 0] * M[:, 1] + P[:, 1] * M[:, 2]; Q22 = P[:, 2] * M[:, 1] + P[:, 3] * M[:, 2]
    W = np.stack([GXi[:, 0] - Q11, GXi[:, 1] - Q12, GXi[:, 2] - Q22], 1) * AX[:, None]
    g1 = e1 * W[:, [0]] + e2 * W[:, [1]]; g2 = e1 * W[:, [1]] + e2 * W[:, [2]]
    g = np.zeros_like(S)
    np.add.at(g, F[:, 1], g1); np.add.at(g, F[:, 2], g2); np.add.at(g, F[:, 0], -g1 - g2)
    # orientation barrier: A (|c| / (c.n) - 1), c = e1 x e2, n = unit centroid direction
    c = np.cross(e1, e2); cn_ = np.linalg.norm(c, axis=1); m = S[F[:, 0]] + S[F[:, 1]] + S[F[:, 2]]
    mn = np.linalg.norm(m, axis=1); n = m / mn[:, None]; s_ = (c * n).sum(1)
    dc = AX[:, None] * (c / cn_[:, None] / s_[:, None] - (cn_ / s_ ** 2)[:, None] * n)
    dn = -AX[:, None] * (cn_ / s_ ** 2)[:, None] * c
    dm = (dn - (dn * n).sum(1)[:, None] * n) / mn[:, None]
    ge1 = np.cross(e2, dc); ge2 = np.cross(dc, e1)
    np.add.at(g, F[:, 1], ge1); np.add.at(g, F[:, 2], ge2); np.add.at(g, F[:, 0], -ge1 - ge2)
    for k in range(3):
        np.add.at(g, F[:, k], dm)
    return E, g


def oriented(S):
    e1, e2, _ = gram(S); return ((np.cross(e1, e2) * (S[F[:, 0]] + S[F[:, 1]] + S[F[:, 2]])).sum(1) > 0).all()


def proj(S, v):
    n = S / np.linalg.norm(S, axis=1)[:, None]; return v - (v * n).sum(1)[:, None] * n


def retract(S):
    return rho * S / np.linalg.norm(S, axis=1)[:, None]


def stretches(S):
    _, _, GS = gram(S)
    # singular values of the sphere->head map: sqrt of eigenvalues of GS^-1 GX
    GSi, _ = inv2(GS)
    a = GSi[:, 0] * GX[:, 0] + GSi[:, 1] * GX[:, 1]; d = GSi[:, 1] * GX[:, 1] + GSi[:, 2] * GX[:, 2]
    b = GSi[:, 0] * GX[:, 1] + GSi[:, 1] * GX[:, 2]; c = GSi[:, 1] * GX[:, 0] + GSi[:, 2] * GX[:, 1]
    m = 0.5 * (a + d); r = np.sqrt(np.maximum(m * m - (a * d - b * c), 0))
    return np.sqrt(m + r), np.sqrt(np.maximum(m - r, 0))


def report(S, tag):
    s1, s2 = stretches(S); w = AX / Ahead
    q = lambda v: ' '.join(f'{np.quantile(v, p):.3f}' for p in (0, .01, .5, .99, 1))
    print(f'{tag}: largest stretch quantiles (0,1,50,99,100%) {q(s1)}; smallest {q(s2)}; '
          f'rms log-stretch {np.sqrt(w @ (np.log(s1) ** 2 + np.log(s2) ** 2)):.4f}', flush=True)


S = retract(R0)
assert oriented(S)
report(S, 'start (step-1 sphere embedding scaled to the head area)')
E, g = energy(S, True); g = proj(S, g)
mem_s, mem_y = [], []; t0 = time.time()
for it in range(1, maxit + 1):
    # two-loop recursion
    q = g.ravel().copy(); al = []
    for s_, y_ in reversed(list(zip(mem_s, mem_y))):
        a = (s_ @ q) / (y_ @ s_); al.append(a); q -= a * y_
    if mem_s:
        q *= (mem_s[-1] @ mem_y[-1]) / (mem_y[-1] @ mem_y[-1])
    for (s_, y_), a in zip(zip(mem_s, mem_y), reversed(al)):
        b = (y_ @ q) / (y_ @ s_); q += (a - b) * s_
    d = proj(S, -q.reshape(-1, 3))
    if (d * g).sum() >= 0:
        d = -g; mem_s, mem_y = [], []
    ok = False
    for attempt in range(2):
        step = 1.0 if mem_s else 1e-2 * rho / max(np.abs(d).max(), 1e-12)
        for _ in range(40):
            Sn = retract(S + step * d)
            En, _ = energy(Sn)
            if np.isfinite(En) and En <= E + 1e-4 * step * (d * g).sum() and oriented(Sn):
                ok = True; break
            step *= 0.5
        if ok or not mem_s:
            break
        mem_s, mem_y = [], []; d = -g                      # reset memory, retry along the gradient
    if not ok:
        print(f'line search failed at iteration {it}'); break
    En, gn = energy(Sn, True); gn = proj(Sn, gn)
    s_ = (Sn - S).ravel(); y_ = (gn - proj(Sn, g)).ravel()
    if y_ @ s_ > 1e-16:
        mem_s.append(s_); mem_y.append(y_)
        if len(mem_s) > 20:
            mem_s.pop(0); mem_y.pop(0)
    rel = (E - En) / max(abs(E), 1e-30)
    S, E, g = Sn, En, gn
    if it % 1000 == 0:
        print(f'it {it}: energy {E:.6f} (per head area {E / Ahead:.5f}), |grad| {np.linalg.norm(g):.2e}, {time.time() - t0:.0f}s', flush=True)
    if np.linalg.norm(g) < 1e-7 * Ahead or (0 <= rel < 1e-13 and it > 100):
        break
report(S, f'final after {it} iterations')
np.savez_compressed(here / out, X=X, F=F, S=S, rho=rho)
