"""Step 2a: can any symmetric coupling matrix phi balance the head?

Unknowns: phi_ij for all pairs (unrestricted). Conditions at the target X with particles at u:
  normal vertex force   n_v . (gradX_mem + sum phi g_ij)_v = 0      (nv equations)
  particle force         tangential part of sum_j phi_ij dd_ij/dx_i = 0   (3N equations, rank 2N)
Minimum-norm least squares (LSQR). Reports residuals, the tangential vertex residual (not imposed),
the coupling scale, and how much of the solution a rank-P Hebbian form can carry.
"""
import sys, time
import numpy as np
from scipy.sparse import coo_matrix, vstack
from scipy.sparse.linalg import lsqr
from common import *
from geodesics import build, normal_matrix, vertex_gradient, peak_gb

def main():
    u = np.load(sys.argv[1])['u'] if len(sys.argv) > 1 else np.load('archived_fit_u.npz')['u']
    N = len(u)
    B = build(X, R, F, u)
    print('geodesic points', B['stats'], f'peak memory {peak_gb():.1f} GB', flush=True)
    n = vertex_normals(X)
    gmem = np.array(engine(X, u).output()['gradX'])
    b_n = (gmem * n).sum(1)
    An = normal_matrix(B, n).T.tocsr()                                # pairs x nv
    # particle tangential gradient rows: for particle i, component k: sum_j phi_ij Pt_ij[k]
    fn = np.cross(X[F[B['face'], 1]] - X[F[B['face'], 0]], X[F[B['face'], 2]] - X[F[B['face'], 0]])
    fn /= np.linalg.norm(fn, axis=1)[:, None]
    def tang(P, idx):
        return P - (P * fn[idx]).sum(1)[:, None] * fn[idx]
    Pti, Ptj = tang(B['Pi'], B['I']), tang(B['Pj'], B['J'])
    npairs = len(B['d']); p = np.arange(npairs)
    rows = np.r_[np.repeat(3 * B['I'], 1)[:, None] + np.arange(3), (3 * B['J'])[:, None] + np.arange(3)].ravel()
    cols = np.r_[np.repeat(p, 3), np.repeat(p, 3)]
    vals = np.r_[Pti.ravel(), Ptj.ravel()]
    Mp = coo_matrix((vals, (rows, cols)), shape=(3 * N, npairs)).tocsr()
    # scale vertex rows and particle rows to comparable units (forces per vertex / per particle)
    import os
    FULL = os.environ.get('FULL') == '1'
    if FULL:
        raise SystemExit('full balance not supported with compact geodesic entries')
    else:
        M = vstack([An.T.tocsr(), Mp]).tocsr(); rhs = np.r_[-b_n, np.zeros(3 * N)]
    print('full balance' if FULL else 'normal balance only')
    t0 = time.time()
    sol = lsqr(M, rhs, atol=1e-12, btol=1e-12, iter_lim=20000)
    w = sol[0]
    print(f'LSQR {time.time() - t0:.0f}s, stop {sol[1]}, iterations {sol[2]}')
    res_n = An.T @ w + b_n
    res_p = (Mp @ w).reshape(N, 3)
    print(f'normal vertex force: before {rms(b_n[:, None]):.4f}, after {rms(res_n[:, None]):.2e}')
    print(f'particle tangential force: after {rms(res_p):.2e}')
    full = gmem + vertex_gradient(B, w)
    ft = full - (full * n).sum(1)[:, None] * n
    f0t = gmem - (gmem * n).sum(1)[:, None] * n
    print(f'tangential vertex force (not imposed): before {rms(f0t):.4f}, after {rms(ft):.4f}')
    Phi = np.zeros((N, N)); Phi[B['I'], B['J']] = w; Phi += Phi.T
    print(f'coupling scale: RMS phi {np.sqrt((w ** 2).mean()):.3e}, max |phi| {np.abs(w).max():.3e}; archived Hebbian RMS '
          f'{np.sqrt((((J / N) * (lambda Q: Q @ Q.T)(np.load("archived_fit_q.npz")["q"]))[B["I"], B["J"]] ** 2).mean()):.3e}')
    ev = np.linalg.eigvalsh(Phi)[::-1]
    tot = (ev ** 2).sum()
    for P in (3, 6, 10, 30, 100):
        top = np.sort(np.abs(ev))[::-1][:P]
        print(f'share of ||phi||^2 in the {P} largest-|eigenvalue| modes: {(top ** 2).sum() / tot:.3f};  positive-part share in top {P} positive: {(np.clip(ev, 0, None)[:P] ** 2).sum() / tot:.3f}')
    print(f'peak memory {peak_gb():.1f} GB')
    np.savez_compressed(root / f'feasible_geo_phi_N{N}_{"full" if FULL else "normal"}.npz', w=w, I=B['I'], J=B['J'])

if __name__ == '__main__':
    main()
