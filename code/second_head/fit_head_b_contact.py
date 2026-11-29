"""Target triangulation of head B with the connectivity of head A, without self-intersection.

Same correspondences as fit_head_b.py (landmark similarity start; closest points of B for every vertex with
agreeing normals, and samples of B pulling their nearest vertex), but each outer iteration minimizes
    E(Y) = alpha [membrane + bending energy of the sheet with rest shape = previous iterate]
           + (1/2) sum_i W_i |Y_i - T_i|^2 + steric barrier (near pairs, ranges from the start state)
with the shell engine (shellmodel.Shell, Newton with sparse Cholesky, line search rejecting any self-intersection).
The barrier diverges at contact and the line search rejects crossings, so the result has no self-intersection.
alpha decreases stage by stage. Writes head_b_target.npz (X, F) and reports distances, quality and crossings.
Usage: python fit_head_b_contact.py [ALPHA_FLOOR]
"""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import diags

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / 'nematic_shell'))
from shellmodel import Shell, gram, dihedral
from spchol import factor
import ctypes as ct
from shellmodel import clib, ptr
clib.contact_marks.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]

src = open(here / 'fit_head_b.py').read().replace('Path(__file__)', f'Path("{here / "fit_head_b.py"}")')
exec(src.split('# graph Laplacian of the edges')[0])          # loads A, B, landmarks, similarity start Y, samples
floor = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
F32 = np.ascontiguousarray(F, np.int32)
S0 = np.load(here.parent / 'nematic_shell' / 'sphere_map.npz')['S']


sh = Shell(S0, F32, gram(Y, F32), np.zeros(1), h=0.02, pe=0.0)
sh.set_rest(gram(Y, F32), dihedral(Y, sh.H)); sh.calibrate_bending(S0 / np.linalg.norm(S0, axis=1).mean()); sh.Vstar = 1.0; sh.Pi = 0.0
sh.dhat, sh.kappa = 0.01, 1.0; rv = sh.local_ranges((Y,), 0.01)
nbr = [[] for _ in range(nv)]
for a_, b_ in np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0):
    nbr[a_].append(b_); nbr[b_].append(a_)
nbr = [np.array(x + [i]) for i, x in enumerate(nbr)]


def set_reference(Yref, alpha):
    """elastic sheet whose rest shape is Yref, with stiffness scaled by alpha"""
    sh.set_rest(gram(Yref, F32), dihedral(Yref, sh.H)); sh.set_kb(); sh.wf = sh.wf * alpha; sh.kb = sh.kb * alpha
    sh.dhat, sh.kappa, sh.rv = 0.01, 1.0, rv


for alpha, beta, iters in [st for st in ((30, 5, 4), (10, 3, 4), (3, 1, 5), (1, 0.5, 6), (0.3, 0.2, 6), (0.1, 0.0, 6)) if st[0] >= floor]:
    for it in range(iters):
        set_reference(Y, alpha)
        nA = vnormals(Y, F); d, j = tree.query(Y); c = VB[j]; w = ((nA * NB[j]).sum(1) > 0.0).astype(float)
        jb = cKDTree(Y).query(VB[samp])[1]; cnt = np.bincount(jb, minlength=nv).astype(float)
        sb = np.stack([np.bincount(jb, weights=VB[samp, k], minlength=nv) for k in range(3)], 1)
        wb = (cnt > 0).astype(float); T = (w[:, None] * c + wb[:, None] * sb / np.maximum(cnt, 1)[:, None]); W = w + wb
        T = T / np.maximum(W, 1e-12)[:, None]; T[W == 0] = Y[W == 0]
        if beta > 0:
            T[lA] = (W[lA, None] * T[lA] + beta * pB) / (W[lA, None] + beta); W[lA] += beta
        Wr = np.repeat(W, 3)
        def tot(Z, grad=False):
            r = sh.energy(Z, grad)
            if grad:
                E, g, _ = r
                if not np.isfinite(E): return np.inf, None
                return E + 0.5 * (Wr * ((Z - T).ravel()) ** 2).sum(), g + Wr * (Z - T).ravel()
            return (r + 0.5 * (Wr * ((Z - T).ravel()) ** 2).sum()) if np.isfinite(r) and sh.crossings(Z) == 0 else np.inf
        for nit in range(40):
            E, g = tot(Y, True)
            K = sh.hessian(Y, project=True) + diags(Wr + 1e-9); f_ = factor(K.tocsc()); z = f_.solve(-g).reshape(-1, 3)
            s_ = 1.0; val = tot(Y); ok = False
            while s_ > 1e-6 and not ok:
                zz = z.copy()
                for rep in range(12):                        # shorten only the moves of vertices in crossing faces
                    Zt = Y + s_ * zz; mark = np.zeros(nv, np.int32)
                    ncr = clib.contact_marks(len(F32), ptr(np.ascontiguousarray(Zt)), ptr(F32), ptr(mark))
                    if ncr == 0:
                        break
                    mk = mark > 0; mk[np.unique(np.concatenate([nbr[v] for v in np.flatnonzero(mk)]))] = True
                    zz[mk] *= 0.3
                if ncr == 0 and tot(Zt) <= val + 1e-4 * s_ * (g @ zz.ravel()):
                    ok = True
                else:
                    s_ *= 0.5
            if not ok:
                break
            z = zz
            Y = Y + s_ * z
            if np.abs(s_ * z).max() < 1e-6:
                break
    d = tree.query(Y)[0]
    print(f'stage alpha {alpha}: rms distance {np.sqrt((d ** 2).mean()):.4f}, max {d.max():.4f}, min quality {quality(Y).min():.3f}, '
          f'crossings {sh.crossings(Y)}', flush=True)
q = quality(Y); dback = cKDTree(Y).query(VB)[0]
area = 0.5 * np.linalg.norm(np.cross(XA[F[:, 1]] - XA[F[:, 0]], XA[F[:, 2]] - XA[F[:, 0]]), axis=1); Rr = np.sqrt(area.sum() / (4 * np.pi))
print(f'final: vertex distance to B rms {np.sqrt((tree.query(Y)[0] ** 2).mean()) / Rr:.4f} R; surface of B to mesh vertices rms {np.sqrt((dback ** 2).mean()) / Rr:.4f} R, '
      f'max {dback.max() / Rr:.3f} R; triangle quality min {q.min():.3f}, 1% {np.quantile(q, 0.01):.3f}, median {np.median(q):.3f}; '
      f'self-intersections {sh.crossings(Y)}')
np.savez_compressed(here / 'head_b_target.npz', X=Y, F=F)
