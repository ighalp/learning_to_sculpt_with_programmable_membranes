"""Own triangulation of head B and an injective starting map onto the sphere.

1. isotropic explicit remeshing of the closed surface head_b_surface.npz to about NF faces (edge length from the
   mean area of an equilateral triangle), checks: closed, manifold, Euler characteristic 2, triangle quality;
2. starting sphere map: the star of one vertex (top of the head) is removed, the remaining disk is embedded in the
   unit disk by Tutte's barycentric map (uniform weights, convex boundary; injective by Tutte's theorem), and the
   disk is lifted to the sphere by inverse stereographic projection, with the removed vertex at the pole;
3. writes headmesh_b.npz (X, F, R) in the format of headmesh9600.npz, for register_sphere.py.
Usage: python remesh_head_b.py [NF]
"""
import sys
from pathlib import Path
import numpy as np
import pymeshlab
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

here = Path(__file__).resolve().parent
NF = int(sys.argv[1]) if len(sys.argv) > 1 else 9600
z = np.load(here / 'head_b_surface.npz'); V, F = z['v'], z['f']
area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
L = np.sqrt(4 * area / NF / np.sqrt(3))
for it in range(4):  # featuredeg 180: no crease is preserved (the bottom cut rim produced slivers)
    ms = pymeshlab.MeshSet(); ms.add_mesh(pymeshlab.Mesh(vertex_matrix=V, face_matrix=F))   # remesh from the input each time
    ms.meshing_isotropic_explicit_remeshing(iterations=30, targetlen=pymeshlab.PureValue(L), adaptive=False, featuredeg=180)
    nf = ms.current_mesh().face_number(); L *= np.sqrt(nf / NF)        # adjust the edge length toward NF faces
m = ms.current_mesh(); X, F = m.vertex_matrix().astype(float), m.face_matrix().astype(np.int64)


def quality(V_, F_):
    a, b, c = V_[F_[:, 0]], V_[F_[:, 1]], V_[F_[:, 2]]
    return 2 * np.sqrt(3) * np.linalg.norm(np.cross(b - a, c - a), axis=1) / (((b - a) ** 2).sum(1) + ((c - b) ** 2).sum(1) + ((a - c) ** 2).sum(1))


E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1); ue, cnt = np.unique(E, axis=0, return_counts=True)
chi = len(X) - len(ue) + len(F); q = quality(X, F)
print(f'remeshed head B: {len(X)} vertices, {len(F)} faces, boundary edges {(cnt == 1).sum()}, non-manifold {(cnt > 2).sum()}, '
      f'Euler characteristic {chi}; quality min {q.min():.3f}, 1% {np.quantile(q, 0.01):.3f}, median {np.median(q):.3f}', flush=True)
assert chi == 2 and (cnt == 2).all()
# outward orientation (positive volume)
vol = np.einsum('ij,ij->i', X[F[:, 0]], np.cross(X[F[:, 1]], X[F[:, 2]])).sum() / 6
if vol < 0:
    F = F[:, [0, 2, 1]]
nv = len(X)
# Tutte map of the disk left after removing the star of the top vertex
p = int(np.argmax(X[:, 1])); star = np.flatnonzero((F == p).any(1)); Fd = np.delete(F, star, 0)
ring_f = F[star]
# boundary loop of the disk: the link of p, ordered by the star faces (each star face (p, a, b) in orientation order)
nxt = {}
for f in ring_f:
    k = int(np.flatnonzero(f == p)[0]); a, b = f[(k + 1) % 3], f[(k + 2) % 3]; nxt[b] = a   # reversed: disk boundary runs opposite
loop = [next(iter(nxt))]
while len(loop) < len(nxt):
    loop.append(nxt[loop[-1]])
loop = np.array(loop); nb = len(loop)
inner = np.setdiff1d(np.arange(nv), np.r_[loop, p]); idx = -np.ones(nv, int); idx[inner] = np.arange(len(inner))
Ed = np.unique(np.sort(np.concatenate([Fd[:, [0, 1]], Fd[:, [1, 2]], Fd[:, [2, 0]]]), axis=1), axis=0)
ang = 2 * np.pi * np.arange(nb) / nb; Ub = np.zeros((nv, 2)); Ub[loop] = np.stack([np.cos(ang), np.sin(ang)], 1)
deg = np.bincount(Ed.ravel(), minlength=nv).astype(float)
rows, cols, vals = [], [], []; rhs = np.zeros((len(inner), 2))
for a_, b_ in ((Ed[:, 0], Ed[:, 1]), (Ed[:, 1], Ed[:, 0])):
    ia = idx[a_]; ok = ia >= 0; ib = idx[b_]
    inn = ok & (ib >= 0); rows += [ia[inn]]; cols += [ib[inn]]; vals += [-np.ones(inn.sum())]
    bd = ok & (ib < 0); np.add.at(rhs, ia[bd], Ub[b_[bd]])
rows += [np.arange(len(inner))]; cols += [np.arange(len(inner))]; vals += [deg[inner]]
Lm = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(inner),) * 2).tocsc()
U = Ub.copy(); U[inner] = np.stack([spsolve(Lm, rhs[:, 0]), spsolve(Lm, rhs[:, 1])], 1)
# orientation of the disk map
e1 = U[Fd[:, 1]] - U[Fd[:, 0]]; e2 = U[Fd[:, 2]] - U[Fd[:, 0]]; cr = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
if np.median(cr) < 0:
    U[:, 1] *= -1; cr = -cr
print(f'Tutte disk map: {nb} boundary vertices, faces with nonpositive orientation {(cr <= 0).sum()}', flush=True)
# inverse stereographic projection from the south pole onto the unit sphere; the boundary circle of radius 1 maps to
# the equator, so the disk is shrunk to radius s to place the boundary near the north pole, where p sits
s = 0.15; W = U * s; r2 = (W ** 2).sum(1)
R = np.stack([2 * W[:, 0] / (1 + r2), (1 - r2) / (1 + r2) * 0 + 2 * W[:, 1] / (1 + r2), (r2 - 1) / (1 + r2)], 1)
R = np.stack([2 * W[:, 0] / (1 + r2), 2 * W[:, 1] / (1 + r2), (1 - r2) / (1 + r2)], 1)      # z = +1 at the disk centre
R[p] = [0, 0, -1.0]
R = -R                                                    # disk centre at the south pole, removed vertex at the north pole
nR = np.cross(R[F[:, 1]] - R[F[:, 0]], R[F[:, 2]] - R[F[:, 0]]); outward = (nR * R[F].mean(1)).sum(1)
print(f'sphere start: faces turned inward {(outward <= 0).sum()} of {len(F)}', flush=True)
if (outward <= 0).sum() > len(F) / 2:
    R[:, 0] *= -1
    nR = np.cross(R[F[:, 1]] - R[F[:, 0]], R[F[:, 2]] - R[F[:, 0]]); outward = (nR * R[F].mean(1)).sum(1)
    print(f'  mirrored: faces turned inward {(outward <= 0).sum()}', flush=True)
np.savez_compressed(here / 'headmesh_b.npz', X=X, F=F.astype(np.int32), R=R)
print('wrote headmesh_b.npz')
