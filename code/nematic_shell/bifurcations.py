"""Soft modes and bifurcations along a release path (release.py output).

For every saved snapshot X(t) of an uncontrolled cooling, the activation a(t) of the run is restored and the lowest
K eigenpairs of the Hessian of H (gas rank-one term included, translations and rotations projected out) are
computed by shift-invert Lanczos. Reported per snapshot: the lowest eigenvalues, and for the lowest mode v
  - its overlap with the displacement toward the head, c = v^T M (X* - X) / (|v|_M |X* - X|_M), whose sign tells
    which direction of the mode leads toward the head;
  - its participation ratio and the centroid on the head of its mass-weighted amplitude (where on the face it lives).
A bifurcation event is a snapshot at which the lowest eigenvalue changes sign from positive to negative. The modes,
states and activations at the events are saved for the pulse design.
Usage: SCULPT_GEO=... python bifurcations.py MATERIAL.npz RELEASE_TAG [--k 4] [--every 1]
"""
import os, argparse, json, time
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh, LinearOperator
from spchol import factor
from shellmodel import Shell, gram, dihedral, matpow_gram, here

ap = argparse.ArgumentParser(); ap.add_argument('material'); ap.add_argument('tag')
ap.add_argument('--k', type=int, default=4); ap.add_argument('--every', type=int, default=1)
args = ap.parse_args()
geo = np.load(here / os.environ.get('SCULPT_GEO', 'sphere_map.npz')); Xh, F, S = geo['X'], geo['F'], geo['S']
mat = np.load(here / args.material); margs = json.loads(str(mat['args']))
sh = Shell(S, F, mat['Gbar'], mat['thbar'], h=margs.get('h', 0.02), pe=float(mat['pe']))
sh.calibrate_bending(S / np.linalg.norm(S, axis=1).mean()); sh.Vstar = float(mat['Vstar']); sh.Pi = float(mat['Pi'])
sh.dhat, sh.kappa, sh.rc = float(mat['hs']), float(mat['kappa_s']), float(mat['rc']); sh.local_ranges((Xh, S), sh.dhat)
if np.abs(mat['xi']).max() > 0:
    sh.xi = np.ascontiguousarray(mat['xi'], float)
if 'mfaces' in mat.files and len(mat['mfaces']):
    sh.set_magnets(mat['mfaces'], mat['M'], rc=float(mat['mrc']))
if 'cap_far' in mat.files and int(mat['cap_far']):
    sh.cap_far(True)
Gs, thsph = gram(S, F), dihedral(S, sh.H); Gp, thp = mat['Gbar'], mat['thbar']; nv = len(Xh)
rel = np.load(here / f'release_{args.tag}.npz'); ramp = json.loads(str(rel['args']))['ramp']
Mw = np.repeat(sh.mass, 3); log = open(here / 'logs' / f'bifurcations_{args.tag}.log', 'w')


def say(s):
    print(s, flush=True); log.write(s + '\n'); log.flush()


def eigs(X, k):
    Kf = (sh.hessian(X, project=False) + sh.gas_hessV(X)).tocsr(); c, uu = sh.gas_rank1(X)
    cen = X.mean(0); R = []
    for d in range(3):
        t_ = np.zeros((nv, 3)); t_[:, d] = 1; R.append(t_.ravel())
    for d in range(3):
        a_ = np.zeros(3); a_[d] = 1; R.append(np.cross(a_, X - cen).ravel())
    R = np.linalg.qr(np.array(R).T)[0]; P = lambda z: z - R @ (R.T @ z)
    lmax = abs(eigsh(Kf, k=1, which='LA', return_eigenvectors=False, tol=1e-3)[0]); sig = 1e-6 * lmax
    for _ in range(40):
        fs = factor((Kf + sig * diags(np.ones(3 * nv))).tocsc())
        if fs is not None:
            break
        sig *= 3
    def op(z):
        z = P(z); y = fs.solve(z)
        if c:
            z2 = fs.solve(uu); y = y - c * (uu @ y) / (1 + c * (uu @ z2)) * z2
        return P(y)
    mu, V = eigsh(LinearOperator(Kf.shape, matvec=op, dtype=float), k=k, which='LA', tol=1e-6)
    lam = 1 / mu - sig; o = np.argsort(lam)
    return lam[o], V[:, o]


ts, Xs = rel['t'], rel['X']; rows = []; ev = []; prev = None; t0 = time.time()
say(f'bifurcations along release {args.tag} ({len(ts)} snapshots, ramp {ramp}), material {args.material}')
for n in range(0, len(ts), args.every):
    t, X = float(ts[n]), Xs[n]; a = 1.0 if ramp <= 0 else min(t / ramp, 1.0)
    sh.set_rest(matpow_gram(Gs, Gp, a), (1 - a) * thsph + a * thp); sh.set_kb()
    lam, V = eigs(X, args.k); v = V[:, 0]
    d = (Xh - X).ravel(); cov = (v * Mw) @ d / np.sqrt(((v * v * Mw).sum()) * ((d * d * Mw).sum()))
    amp = (v.reshape(-1, 3) ** 2).sum(1) * sh.mass; amp /= amp.sum(); pr = 1 / (nv * (amp ** 2).sum())
    loc = amp @ Xh
    rows.append([t, a, *lam[:4], cov, pr, *loc])
    flag = prev is not None and prev > 0 and lam[0] < 0
    say(f'  t {t:8.3f} a {a:.3f}: lowest eigenvalues {np.round(lam, 7).tolist()}; mode 0 overlap with the way to the head {cov:+.3f}, '
        f'participation {pr:.4f}, centered on the head at {np.round(loc, 2).tolist()}{"   <-- BIFURCATION" if flag else ""}; {time.time() - t0:.0f}s')
    if flag or lam[0] < 0:
        ev.append(dict(n=n, t=t, a=a, lam=lam, V=V))
    prev = lam[0]
np.savez_compressed(here / f'bifurcations_{args.tag}.npz', log=np.array(rows),
                    ev_n=np.array([e['n'] for e in ev], int), ev_t=np.array([e['t'] for e in ev]), ev_a=np.array([e['a'] for e in ev]),
                    ev_lam=np.array([e['lam'] for e in ev]) if ev else np.zeros((0, args.k)),
                    ev_V=np.array([e['V'] for e in ev]) if ev else np.zeros((0, 3 * nv, args.k)))
say(f'{len(ev)} snapshots with a negative eigenvalue; sign changes at t = {[round(float(r[0]), 3) for i, r in enumerate(rows) if i and rows[i - 1][2] > 0 and r[2] < 0]}')
