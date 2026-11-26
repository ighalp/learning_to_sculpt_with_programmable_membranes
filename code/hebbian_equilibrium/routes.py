"""Per-pair force matrices of the linear geodesic law (engine pair law 4, graph.inc), at fixed X and u.

For every pair i<j the discrete intrinsic distance d_ij runs straight from x_i to a corner of its face,
along mesh edges (Dijkstra), and straight from a corner of j's face to x_j; same-face pairs use the
direct segment. This module returns
  d       : (npairs,) distances
  An      : sparse (npairs x nv) normal projections g_ij,v . n_v of the vertex gradients of d_ij
  At      : sparse (npairs x 3nv) full vertex gradients of d_ij (for checks and tangential residuals)
  Pi, Pj  : (npairs x 3) gradients of d_ij with respect to x_i and x_j (physical coordinates)
so that the pair energy is sum phi_ij d_ij, the vertex force is F_v = -sum phi_ij g_ij,v and the
particle force is F_i = -sum_j phi_ij dd_ij/dx_i (projected on the face plane).
"""
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def charts(R, F, u):
    """Face and barycentric weights of each pointer vector by central projection on the reference mesh."""
    cent = R[F].mean(1); cent /= np.linalg.norm(cent, axis=1)[:, None]
    cand = cKDTree(cent).query(u, k=12)[1]
    face = np.full(len(u), -1); lam = np.zeros((len(u), 3))
    inv = np.linalg.inv(R[F].transpose(0, 2, 1))          # columns r_a, r_b, r_c
    for i in range(len(u)):
        for f in cand[i]:
            l = inv[f] @ u[i]
            if l.sum() > 0:
                l = l / l.sum()
                if (l >= -1e-12).all():
                    face[i] = f; lam[i] = l; break
    assert (face >= 0).all()
    return face, lam


def build(X, R, F, u):
    nv, N = len(X), len(u)
    face, lam = charts(R, F, u)
    x = np.einsum('ik,ikd->id', lam, X[F[face]])
    corners = F[face]                                       # (N,3)
    leg = np.linalg.norm(x[:, None, :] - X[corners], axis=2)
    # edge graph plus one virtual source node per particle (edges source -> its corners only)
    E = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1), axis=0)
    elen = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
    rows = np.r_[E[:, 0], E[:, 1], np.repeat(nv + np.arange(N), 3)]
    cols = np.r_[E[:, 1], E[:, 0], corners.ravel()]
    vals = np.r_[elen, elen, leg.ravel()]
    G = csr_matrix((vals, (rows, cols)), shape=(nv + N, nv + N))
    dist, pred = dijkstra(G, directed=True, indices=nv + np.arange(N), return_predecessors=True)
    I, Jx = np.triu_indices(N, 1)
    npairs = len(I)
    d = np.zeros(npairs); Pi = np.zeros((npairs, 3)); Pj = np.zeros((npairs, 3))
    gr, gc, gv = [], [], []                                  # sparse entries of full vertex gradients (pair, 3v+k, value)

    def add(p, v, vec):
        gr.append(np.repeat(p, 3)); gc.append((3 * v[:, None] + np.arange(3)).ravel()); gv.append(vec.ravel())

    same = face[I] == face[Jx]
    # same-face pairs: direct segment
    ps = np.where(same)[0]
    if len(ps):
        seg = x[I[ps]] - x[Jx[ps]]; L = np.linalg.norm(seg, axis=1); t = seg / np.where(L > 1e-14, L, 1)[:, None]
        d[ps] = L; Pi[ps] = t; Pj[ps] = -t
    # other pairs, grouped by source particle i
    for i in range(N - 1):
        js = np.arange(i + 1, N); pidx = (i * (2 * N - i - 1)) // 2 + (js - i - 1)
        keep = ~same[pidx]; js, pidx = js[keep], pidx[keep]
        if not len(js):
            continue
        cand = dist[i][corners[js]] + leg[js]               # (m,3)
        h = cand.argmin(1); d[pidx] = cand[np.arange(len(js)), h]
        cj = corners[js, h]
        # target leg: from corner cj to x_j
        segj = x[js] - X[cj]; Lj = np.linalg.norm(segj, axis=1); tj = segj / np.where(Lj > 1e-14, Lj, 1)[:, None]
        Pj[pidx] = tj; add(pidx, cj, -tj)
        # walk the Dijkstra tree back to the source node
        cur = cj.copy(); active = np.ones(len(js), bool)
        while active.any():
            prev = pred[i][cur]
            src = prev == nv + i                              # reached the source: cur is a corner of i's face
            step = active & ~src & (prev >= 0)
            if step.any():
                a, b = prev[step], cur[step]
                seg = X[b] - X[a]; L = np.linalg.norm(seg, axis=1); t = seg / L[:, None]
                add(pidx[step], b, t); add(pidx[step], a, -t)
            fin = active & src
            if fin.any():
                c0 = cur[fin]; seg = X[c0] - x[i]; L = np.linalg.norm(seg, axis=1)
                t = seg / np.where(L > 1e-14, L, 1)[:, None]
                add(pidx[fin], c0, t); Pi[pidx[fin]] = -t
            assert not (active & ~src & (prev < 0)).any(), 'broken predecessor chain'
            cur = np.where(step, prev, cur); active = step
    # endpoint gradients carried to the vertices of each particle's face through its weights
    for P, idx in ((Pi, I), (Pj, Jx)):
        for k in range(3):
            add(np.arange(npairs), corners[idx, k], P * lam[idx, k][:, None])
    At = coo_matrix((np.concatenate(gv), (np.concatenate(gr), np.concatenate(gc))), shape=(npairs, 3 * nv)).tocsr()
    return dict(face=face, lam=lam, x=x, I=I, J=Jx, d=d, At=At, Pi=Pi, Pj=Pj)


def normal_matrix(At, n):
    """Project the full vertex gradients on vertex normals: (npairs x nv)."""
    nv = len(n)
    D = coo_matrix((n.ravel(), (np.arange(3 * nv), np.repeat(np.arange(nv), 3))), shape=(3 * nv, nv)).tocsr()
    return (At @ D).tocsr()
