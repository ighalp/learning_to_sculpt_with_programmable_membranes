"""Step 1: target mesh for the Hebbian equilibrium fit.

Reference: icosphere with 5,120 faces (2,562 vertices), outward-oriented. Target head: each reference
vertex is moved along its direction r_v to the outer intersection with the registered 9,600-face head
(head9600.npz), so X_v = r_v * radius(r_v). Writes target5120.npz with R, F, X.
"""
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent


def icosphere(levels):
    t = (1 + 5 ** .5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(levels):
        cache, NF = {}, []

        def mid(i, j):
            k = (min(i, j), max(i, j))
            if k not in cache:
                m = V[i] + V[j]; V.append(m / np.linalg.norm(m)); cache[k] = len(V) - 1
            return cache[k]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            NF += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = NF
    V = np.array(V); F = np.array(F)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = (n * V[F[:, 0]]).sum(1) < 0
    F[flip] = F[flip][:, [0, 2, 1]]
    return V, F


def outer_radius(X, F, dirs):
    """Largest positive intersection of rays from the origin with the triangle mesh (X, F)."""
    a, b, c = X[F[:, 0]], X[F[:, 1]], X[F[:, 2]]
    out = np.full(len(dirs), -np.inf)
    for s in range(0, len(dirs), 64):
        d = dirs[s:s + 64]
        e1, e2 = b - a, c - a
        p = np.cross(d[:, None, :], e2[None])
        det = (e1[None] * p).sum(2)
        inv = 1 / np.where(np.abs(det) > 1e-14, det, np.nan)
        tv = -a[None]
        u = (tv * p).sum(2) * inv
        q = np.cross(tv, e1[None])
        v = (d[:, None, :] * q).sum(2) * inv
        t = (e2[None] * q).sum(2) * inv
        ok = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 0)
        out[s:s + 64] = np.where(ok, t, -np.inf).max(1)
    assert np.isfinite(out).all()
    return out


if __name__ == '__main__':
    h = np.load(root / 'head9600.npz')
    R, F = icosphere(4)
    rad = outer_radius(h['X'], h['F'], R)
    X = R * rad[:, None]
    np.savez_compressed(root / 'target5120.npz', R=R, F=F, X=X)
    e = np.r_[[np.linalg.norm(X[F[:, k]] - X[F[:, (k + 1) % 3]], axis=1) for k in range(3)]].ravel()
    a, b, c = X[F[:, 0]], X[F[:, 1]], X[F[:, 2]]
    q = 2 * np.sqrt(3) * np.linalg.norm(np.cross(b - a, c - a), axis=1) / (
        ((b - a) ** 2).sum(1) + ((c - b) ** 2).sum(1) + ((a - c) ** 2).sum(1))
    orient = (np.cross(b - a, c - a) * (a + b + c)).sum(1)
    print(f'vertices {len(R)}, faces {len(F)}; head radius range {rad.min():.3f}-{rad.max():.3f}')
    print(f'edge length range {e.min():.4f}-{e.max():.4f}, 1-99 pct {np.percentile(e, 1):.4f}-{np.percentile(e, 99):.4f}')
    print(f'triangle quality min {q.min():.3f}, 1st pct {np.percentile(q, 1):.3f}; faces facing inward {int((orient <= 0).sum())}')
