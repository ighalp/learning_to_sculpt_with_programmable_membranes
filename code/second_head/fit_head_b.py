"""Target triangulation of head B with the connectivity of head A (non-rigid closest-point registration).

The 9,600-face mesh of head A (headmesh9600.npz) is deformed onto the smooth closed surface of head B
(head_b_surface.npz), so that both targets share their triangles, vertex labels and sphere registration.
1. similarity alignment (rotation, translation, scale) by iterative closest points;
2. landmarks found on both heads by the same rules: nose tip, chin, top of the head, outer points of both ears;
3. non-rigid iterations: positions Y minimize
       sum_i w_i |Y_i - c_i|^2 + alpha sum_edges |(Y_i - Y_j) - (Y'_i - Y'_j)|^2 + beta sum_landmarks |Y_l - p_l|^2,
   c_i the closest point of B to Y'_i (Y' the previous iterate), w_i = 0 when the normals disagree; the stiffness alpha
   decreases stage by stage and the landmark weight beta with it;
4. final projection onto B with tangential smoothing to restore triangle quality.
Reported: distance between the triangulation and the surface of B (both directions), triangle quality, orientation
and self-intersections. Writes head_b_target.npz (X, F).
"""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'nematic_shell'))
from shellmodel import clib, ptr

A = np.load(here.parent / 'hebbian_equilibrium' / 'headmesh9600.npz'); XA, F = A['X'].astype(float), A['F'].astype(np.int64)
B = np.load(here / 'head_b_surface.npz'); VB, FB = B['v'], B['f']; ycut = float(B['ycut'])
nv = len(XA)


def vnormals(V, Fm):
    n = np.zeros_like(V); c = np.cross(V[Fm[:, 1]] - V[Fm[:, 0]], V[Fm[:, 2]] - V[Fm[:, 0]])
    for k in range(3):
        np.add.at(n, Fm[:, k], c)
    return n / np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-30)


NB = vnormals(VB, FB); tree = cKDTree(VB)


def quality(V):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return 2 * np.sqrt(3) * np.linalg.norm(np.cross(b - a, c - a), axis=1) / (((b - a) ** 2).sum(1) + ((c - b) ** 2).sum(1) + ((a - c) ** 2).sum(1))


def landmarks(V):
    """nose tip, chin, top, right and left ear outer points (same rules on both heads)"""
    c = V.mean(0); h = V[:, 1].max() - V[:, 1].min()
    mid = np.abs(V[:, 0] - c[0]) < 0.08 * h
    nose = np.argmax(np.where(mid & (V[:, 1] > c[1] - 0.25 * h) & (V[:, 1] < c[1] + 0.1 * h), V[:, 2], -np.inf))
    front = mid & (V[:, 1] < V[nose, 1] - 0.12 * h) & (V[:, 1] > V[nose, 1] - 0.45 * h)
    chin = np.argmax(np.where(front, V[:, 2], -np.inf))           # most forward point of the midline below the mouth
    top = np.argmax(V[:, 1])
    band = (V[:, 1] > V[nose, 1] - 0.1 * h) & (V[:, 1] < V[nose, 1] + 0.15 * h)
    er = np.argmax(np.where(band, V[:, 0], -np.inf)); el = np.argmin(np.where(band, V[:, 0], np.inf))
    return np.array([nose, chin, top, er, el])


# 1. similarity transform from the five landmarks (move A onto B)
lA = landmarks(XA); lB_idx = landmarks(VB); pB = VB[lB_idx]; P, Q = XA[lA], pB
mp, mq = P.mean(0), Q.mean(0); U, S_, Vt = np.linalg.svd((P - mp).T @ (Q - mq)); R = (U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt).T
s = S_.sum() / ((P - mp) ** 2).sum(); Y = s * (XA - mp) @ R.T + mq
print(f'landmark similarity: scale {s:.3f}; landmark offsets {np.round(np.linalg.norm(Y[lA] - pB, axis=1), 3).tolist()}; '
      f'rms closest distance {np.sqrt((tree.query(Y)[0] ** 2).mean()):.4f}')
rng = np.random.default_rng(0); samp = rng.choice(len(VB), 40000, replace=False)
# graph Laplacian of the edges
E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
I = np.r_[E[:, 0], E[:, 1], E[:, 0], E[:, 1]]; J = np.r_[E[:, 1], E[:, 0], E[:, 0], E[:, 1]]
L = coo_matrix((np.r_[-np.ones(2 * len(E)), np.ones(2 * len(E))], (I, J)), shape=(nv, nv)).tocsr()
Pl = coo_matrix((np.ones(5), (lA, lA)), shape=(nv, nv)).tocsr()
AFLOOR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.06
for alpha, beta, iters in [st for st in ((50, 10, 6), (20, 10, 6), (8, 5, 6), (3, 2, 6), (1, 1, 8), (0.4, 0.5, 8), (0.15, 0.2, 10), (0.06, 0.0, 10)) if st[0] >= AFLOOR]:
    for it in range(iters):
        nA = vnormals(Y, F); d, j = tree.query(Y); c = VB[j]
        w = ((nA * NB[j]).sum(1) > 0.0).astype(float)
        # reverse correspondences: samples of B pull their nearest vertex of the mesh
        jb = cKDTree(Y).query(VB[samp])[1]; cnt = np.bincount(jb, minlength=nv).astype(float)
        sb = np.zeros((nv, 3))
        for k in range(3):
            sb[:, k] = np.bincount(jb, weights=VB[samp, k], minlength=nv)
        wb = (cnt > 0).astype(float); bbar = sb / np.maximum(cnt, 1)[:, None]
        K = (diags(w + wb) + alpha * L + beta * Pl).tocsc(); lu = splu(K)
        rhs = w[:, None] * c + wb[:, None] * bbar + alpha * (L @ Y)
        if beta > 0:
            rhs[lA] += beta * pB
        Y = lu.solve(rhs)
    d, j = tree.query(Y)
    cY = np.cross(Y[F[:, 1]] - Y[F[:, 0]], Y[F[:, 2]] - Y[F[:, 0]]); turned = ((cY * NB[tree.query(Y[F].mean(1))[1]]).sum(1) < 0).sum()
    print(f'stage alpha {alpha}: rms distance {np.sqrt((d ** 2).mean()):.4f}, max {d.max():.4f}, normal-agreeing {w.mean():.3f}, '
          f'B covered {(cKDTree(Y).query(VB[samp])[0] < 0.05).mean():.3f}, min quality {quality(Y).min():.3f}, turned faces {turned}', flush=True)
# 4. projection with tangential smoothing
nbr = [[] for _ in range(nv)]
for a, b in E:
    nbr[a].append(b); nbr[b].append(a)
for it in range(15):
    d, j = tree.query(Y); nn = NB[j]
    Y = Y - ((Y - VB[j]) * nn).sum(1)[:, None] * nn          # project along the normal of B
    avg = np.array([Y[n_].mean(0) for n_ in nbr]); dlt = avg - Y; dlt -= (dlt * nn).sum(1)[:, None] * nn
    Y = Y + 0.3 * dlt                                          # tangential smoothing
d, j = tree.query(Y); nn = NB[j]; Y = Y - ((Y - VB[j]) * nn).sum(1)[:, None] * nn
q = quality(Y)
cA = np.cross(XA[F[:, 1]] - XA[F[:, 0]], XA[F[:, 2]] - XA[F[:, 0]]); cB = np.cross(Y[F[:, 1]] - Y[F[:, 0]], Y[F[:, 2]] - Y[F[:, 0]])
nfB = cB / np.linalg.norm(cB, axis=1)[:, None]; cen = Y[F].mean(1); dB, jB = tree.query(cen)
flipped = ((nfB * NB[jB]).sum(1) < 0).sum()
crossings = clib.contacts(len(F), ptr(np.ascontiguousarray(Y)), ptr(np.ascontiguousarray(F, np.int32)))
dback = cKDTree(Y).query(VB)[0]
area = 0.5 * np.linalg.norm(np.cross(XA[F[:, 1]] - XA[F[:, 0]], XA[F[:, 2]] - XA[F[:, 0]]), axis=1); R = np.sqrt(area.sum() / (4 * np.pi))
print(f'final: vertex distance to B rms {np.sqrt((tree.query(Y)[0] ** 2).mean()) / R:.4f} R; surface of B to mesh vertices rms {np.sqrt((dback ** 2).mean()) / R:.4f} R, '
      f'max {dback.max() / R:.3f} R; triangle quality min {q.min():.3f}, 1% {np.quantile(q, 0.01):.3f}, median {np.median(q):.3f} (head A min {quality(XA).min():.3f}); '
      f'faces turned against B normals {flipped}; self-intersections {crossings}')
np.savez_compressed(here / (sys.argv[2] if len(sys.argv) > 2 else 'head_b_target.npz'), X=Y, F=F)
