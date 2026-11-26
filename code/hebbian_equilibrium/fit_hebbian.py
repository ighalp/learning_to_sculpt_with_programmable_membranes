"""Step 2b: fit vector charges Q (N x P) so that the joint energy E_Q is in equilibrium at the target head.

Particles fixed at pointer vectors u. Couplings phi = (J/N) Q Q^T (Hebbian, rank P). Residuals:
  r_n = n_v . (gradX_mem + sum phi g_ij)_v                 (normal vertex force, nv)
  r_p = tangential part of sum_j phi_ij dd_ij/dx_i          (particle force, 3N, rank 2N)
Objective L = mean(r_n^2) + mean(|r_p|^2). The tangential vertex force is not imposed; it is reported.
Usage: python fit_hebbian.py [P] [restarts]
"""
import sys, time
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from common import *
from geodesics import build, normal_matrix, vertex_gradient, peak_gb


def setup(u):
    N = len(u)
    B = build(X, R, F, u)
    n = vertex_normals(X)
    gmem = np.array(engine(X, u).output()['gradX'])
    An = normal_matrix(B, n)                                           # nv x pairs
    fn = np.cross(X[F[B['face'], 1]] - X[F[B['face'], 0]], X[F[B['face'], 2]] - X[F[B['face'], 0]])
    fn /= np.linalg.norm(fn, axis=1)[:, None]
    tang = lambda P, idx: P - (P * fn[idx]).sum(1)[:, None] * fn[idx]
    Pti, Ptj = tang(B['Pi'], B['I']), tang(B['Pj'], B['J'])
    npairs = len(B['d']); p = np.arange(npairs)
    rows = np.r_[((3 * B['I'])[:, None] + np.arange(3)).ravel(), ((3 * B['J'])[:, None] + np.arange(3)).ravel()]
    cols = np.r_[np.repeat(p, 3), np.repeat(p, 3)]
    Mp = coo_matrix((np.r_[Pti.ravel(), Ptj.ravel()], (rows, cols)), shape=(3 * N, npairs)).tocsr()
    return dict(B=B, n=n, gmem=gmem, b_n=(gmem * n).sum(1), An=An, Mp=Mp, AnT=An.T.tocsr(), MpT=Mp.T.tocsr())


def residuals(S, w):
    return S['An'] @ w + S['b_n'], S['Mp'] @ w


def objective(qflat, S, N, P):
    Q = qflat.reshape(N, P); B = S['B']
    w = (J / N) * (Q[B['I']] * Q[B['J']]).sum(1)
    rn, rp = residuals(S, w)
    nv = len(rn)
    L = (rn @ rn) / nv + (rp @ rp) / N
    s = 2 * (S['AnT'] @ rn) / nv + 2 * (S['MpT'] @ rp) / N          # dL/dw per pair
    G = coo_matrix((np.r_[s, s], (np.r_[B['I'], B['J']], np.r_[B['J'], B['I']])), shape=(N, N)).tocsr()
    grad = (J / N) * (G @ Q)
    return L, grad.ravel()


def report(S, Q, label):
    B = S['B']; N = len(Q)
    w = (J / N) * (Q[B['I']] * Q[B['J']]).sum(1)
    rn, rp = residuals(S, w)
    full = S['gmem'] + vertex_gradient(B, w)
    ft = full - (full * S['n']).sum(1)[:, None] * S['n']
    f0t = S['gmem'] - (S['gmem'] * S['n']).sum(1)[:, None] * S['n']
    print(f'{label}: normal vertex RMS {rms(rn[:, None]):.4f} (no charges {rms(S["b_n"][:, None]):.4f}), '
          f'particle RMS {rms(rp.reshape(-1, 3)):.4f}, tangential vertex RMS {rms(ft):.4f} (no charges {rms(f0t):.4f}), '
          f'RMS phi {np.sqrt((w ** 2).mean()):.3e}, RMS |q| {np.sqrt((Q ** 2).sum(1).mean()):.3f}, peak memory {peak_gb():.1f} GB', flush=True)
    return rms(rn[:, None])


def main():
    P = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    restarts = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    u = np.load('archived_fit_u.npz')['u']; N = len(u)
    t0 = time.time(); S = setup(u); print(f'setup {time.time() - t0:.0f}s, N={N}, P={P}', flush=True)
    starts = []
    try:
        f = np.load(f'feasible_geo_phi_N{N}_normal.npz')
        Phi = np.zeros((N, N)); Phi[f['I'], f['J']] = f['w']; Phi += Phi.T
        ev, V = np.linalg.eigh(Phi); top = np.argsort(ev)[::-1][:P]
        starts.append(('unrestricted top modes', V[:, top] * np.sqrt(np.clip(ev[top], 0, None) * N / J)))
    except FileNotFoundError:
        pass
    rng = np.random.default_rng(11)
    for r in range(restarts):
        starts.append((f'random {r}', rng.normal(size=(N, P)) * 0.5))
    starts.append(('archived charges', np.load('archived_fit_q.npz')['q'][:, :P]))
    best = None
    for name, Q0 in starts:
        report(S, Q0, f'start [{name}]')
        t0 = time.time()
        res = minimize(objective, Q0.ravel(), args=(S, N, P), jac=True, method='L-BFGS-B',
                       options=dict(maxiter=4000, maxcor=30, ftol=1e-15, gtol=1e-12))
        Q = res.x.reshape(N, P)
        print(f'  L-BFGS {time.time() - t0:.0f}s, {res.nit} iterations, objective {res.fun:.5e}, message {res.message}', flush=True)
        r = report(S, Q, f'  fitted [{name}]')
        if best is None or res.fun < best[0]:
            best = (res.fun, Q, name)
    np.savez_compressed(root / f'hebbian_fit_N{N}_P{P}.npz', q=best[1], u=u, objective=best[0], start=best[2])
    print('best start:', best[2], 'objective', best[0])


if __name__ == '__main__':
    main()
