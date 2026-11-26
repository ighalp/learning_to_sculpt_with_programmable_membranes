"""Exact polyhedral geodesics between all particle pairs (FlipOut, potpourri3d) and their force data.

Particles are inserted as vertices by splitting their triangles in plane, which leaves the surface
unchanged. Each geodesic is a straight line inside every triangle it crosses. By the envelope theorem
the gradient of its length with respect to the mesh vertices comes only from its kinks: a kink
kappa = tau_in - tau_out at a point (1-t) X_a + t X_b of an original edge contributes (1-t) kappa to a and
t kappa to b, a kink at an original vertex contributes kappa to it, and the end directions act on the
particle positions x_i, which the face vertices carry with weights lambda.

Memory: paths are converted to compact entries (pair, vertex, gradient vector) block by block, in
single precision, so all pairs of 1,000 particles need about 1 GB.
"""
import os, resource
from multiprocessing import Pool
import numpy as np
import potpourri3d as pp3d
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from routes import charts

_S = None; _PV = None


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 3     # macOS reports bytes


def split_mesh(X, F, face, x):
    V = [*X]; tri = {f: [tuple(F[f])] for f in set(face.tolist())}; pv = np.zeros(len(x), int)

    def inside(p, a, b, c):
        n = np.cross(b - a, c - a); A = n @ n
        l1 = np.cross(c - b, p - b) @ n / A; l2 = np.cross(a - c, p - c) @ n / A
        return min(l1, l2, 1 - l1 - l2) >= -1e-12
    for i in range(len(x)):
        V.append(x[i]); k = len(V) - 1; pv[i] = k; lst = tri[face[i]]
        for s, (a, b, c) in enumerate(lst):
            if inside(x[i], V[a], V[b], V[c]):
                lst[s:s + 1] = [(a, b, k), (b, c, k), (c, a, k)]; break
        else:
            raise RuntimeError(f'particle {i} not found in its face')
    Fs = [tuple(F[f]) for f in range(len(F)) if f not in tri] + [t for lst in tri.values() for t in lst]
    return np.array(V), np.array(Fs), pv


def _init(Vs, Fs, pv):
    global _S, _PV
    _S = pp3d.EdgeFlipGeodesicSolver(Vs, Fs); _PV = pv


def _paths(task):
    s, pairs = task
    return s, [_S.find_geodesic_path(_PV[i], _PV[j]) for i, j in pairs]


def _classify(paths, p0, X, E, emid, vtree):
    """Kink entries of one block of paths whose first pair index is p0."""
    lens = np.array([len(P) for P in paths]); allp = np.concatenate(paths)
    start = np.r_[0, np.cumsum(lens)[:-1]]; last = start + lens - 1
    seg = np.diff(allp, axis=0); L = np.linalg.norm(seg, axis=1)
    tau = seg / np.where(L > 1e-15, L, 1)[:, None]
    valid = np.ones(len(seg), bool); valid[last[:-1]] = False
    d = np.add.reduceat(L * valid, start)
    Pi, Pj = -tau[start], tau[last - 1]
    interior = np.ones(len(allp), bool); interior[start] = False; interior[last] = False
    ip = np.where(interior)[0]
    kink = tau[ip - 1] - tau[ip]
    pair = p0 + np.repeat(np.arange(len(paths)), lens)[ip]
    q = allp[ip]
    dv, vi = vtree.query(q)
    at_v = dv < 1e-9
    out_p, out_v, out_g = [pair[at_v]], [vi[at_v]], [kink[at_v]]
    rest = np.where(~at_v)[0]
    cand = emid.query(q[rest], k=24)[1]
    a, b = X[E[cand, 0]], X[E[cand, 1]]
    t = ((q[rest][:, None, :] - a) * (b - a)).sum(2) / ((b - a) ** 2).sum(2)
    dist = np.linalg.norm(a + t[..., None] * (b - a) - q[rest][:, None, :], axis=2)
    del a, b
    ok = (dist < 1e-8) & (t > -1e-9) & (t < 1 + 1e-9)
    on_e = ok.any(1); best = ok.argmax(1)
    re = rest[on_e]; ce = cand[on_e, best[on_e]]; te = t[on_e, best[on_e]]
    out_p += [pair[re], pair[re]]; out_v += [E[ce, 0], E[ce, 1]]
    out_g += [(1 - te)[:, None] * kink[re], te[:, None] * kink[re]]
    inface = rest[~on_e]
    kin = np.linalg.norm(kink[inface], axis=1) if len(inface) else np.zeros(1)
    if kin.max() > 1e-5:
        raise RuntimeError(f'{int((kin > 1e-5).sum())} kinked points not on an edge or vertex (max kink {kin.max():.2e})')
    stats = np.array([len(ip), at_v.sum(), on_e.sum(), len(inface), (kin > 1e-9).sum()])
    return (d, Pi, Pj, np.concatenate(out_p).astype(np.int32), np.concatenate(out_v).astype(np.int32),
            np.concatenate(out_g).astype(np.float32), stats)


def build(X, R, F, u, workers=None, block=4000):
    nv, N = len(X), len(u)
    face, lam = charts(R, F, u)
    x = np.einsum('ik,ikd->id', lam, X[F[face]])
    Vs, Fs, pv = split_mesh(X, F, face, x)
    I, Jx = np.triu_indices(N, 1)
    npairs = len(I)
    E = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1), axis=0)
    emid = cKDTree((X[E[:, 0]] + X[E[:, 1]]) / 2); vtree = cKDTree(X)
    d = np.zeros(npairs); Pi = np.zeros((npairs, 3)); Pj = np.zeros((npairs, 3))
    ep, ev, eg = [], [], []; stats = np.zeros(5, int)
    tasks = [(s, np.c_[I[s:s + block], Jx[s:s + block]]) for s in range(0, npairs, block)]
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 2))
    with Pool(workers, initializer=_init, initargs=(Vs, Fs, pv)) as pool:
        for s, paths in pool.imap_unordered(_paths, tasks):
            dd, pi, pj, p_, v_, g_, st = _classify(paths, s, X, E, emid, vtree)
            n_ = len(paths); d[s:s + n_] = dd; Pi[s:s + n_] = pi; Pj[s:s + n_] = pj
            ep.append(p_); ev.append(v_); eg.append(g_); stats += st
            del paths
    # end directions carried by the face vertices of each particle
    for P, idx in ((Pi, I), (Pj, Jx)):
        for k in range(3):
            ep.append(np.arange(npairs, dtype=np.int32)); ev.append(F[face[idx], k].astype(np.int32))
            eg.append((P * lam[idx, k][:, None]).astype(np.float32))
    ent = dict(pair=np.concatenate(ep), vert=np.concatenate(ev), grad=np.concatenate(eg))
    return dict(face=face, lam=lam, x=x, I=I, J=Jx, d=d, Pi=Pi, Pj=Pj, ent=ent, nv=nv,
                stats=dict(points=int(stats[0]), at_vertex=int(stats[1]), on_edge=int(stats[2]), in_face=int(stats[3]), small_kinks_dropped=int(stats[4])))


def vertex_gradient(B, w):
    """Sum over pairs of w_ij times the gradient of d_ij with respect to X_v: (nv, 3)."""
    e = B['ent']; wp = w[e['pair']]
    return np.stack([np.bincount(e['vert'], weights=wp * e['grad'][:, k], minlength=B['nv']) for k in range(3)], 1)


def normal_matrix(B, n):
    """(nv x npairs) matrix of normal projections n_v . grad_v d_ij."""
    e = B['ent']
    vals = (e['grad'] * n[e['vert']].astype(np.float32)).sum(1)
    return coo_matrix((vals.astype(np.float64), (e['vert'], e['pair'])), shape=(B['nv'], len(B['d']))).tocsr()


def directional(B, v):
    """Directional derivative of every d_ij along a vertex displacement field v (nv, 3)."""
    e = B['ent']
    return np.bincount(e['pair'], weights=(e['grad'] * v[e['vert']]).sum(1), minlength=len(B['d']))
