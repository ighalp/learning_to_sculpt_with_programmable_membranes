"""Deciding modes at a bifurcation of an uncontrolled cooling, for the pulse design.

At snapshot NB of release_TAG.npz (activation restored) the K lowest eigenpairs of the Hessian are computed. For
every unstable mode psi (omega < 0) we take its support, the vertices that carry 90% of its mass-weighted amplitude,
and its local overlap with the way to the head on that support,
    c_loc = psi_S^T M (X* - X)_S / (|psi_S|_M |(X* - X)_S|_M),
which is the overlap of Eq. (overlap) restricted to the vertices the mode moves. Modes with |c_loc| >= CMIN are
deciding; they are oriented so that c_loc > 0 (toward the head). The force the shell already exerts along each mode,
f0 = psi^T (-grad H)(X), is the residual asymmetry a pulse has to beat. For each deciding mode we also choose the
field axis (x, y or z) along which a uniform field has the largest possible projection on the mode, |T_b(e)|.
Writes tilt_TAG.npz for design_magnetic.py --tilt (modes scaled by 1/(SAFETY |f0|), so that --tau 1 requires
psi.F_Z >= SAFETY |f0|).
Usage: python pulse_prep.py MATERIAL.npz TAG NB [--k 30] [--cmin 0.3] [--bmag 4] [--safety 2]
"""
import os, argparse, json
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh, LinearOperator
from spchol import factor
from shellmodel import Shell, gram, dihedral, matpow_gram, here, mlib, ptr

ap = argparse.ArgumentParser(); ap.add_argument('material'); ap.add_argument('tag'); ap.add_argument('nb', type=int)
ap.add_argument('--k', type=int, default=30); ap.add_argument('--cmin', type=float, default=0.3)
ap.add_argument('--highpass', type=int, default=0, help='compare modes with the local relief: X*-X minus its average over N rounds of neighbour smoothing')
ap.add_argument('--combined', action='store_true', help='one target: the part of the way to the head in the span of the unstable modes')
ap.add_argument('--bmag', type=float, default=4.0); ap.add_argument('--safety', type=float, default=2.0)
args = ap.parse_args()
geo = np.load(here / os.environ.get('SCULPT_GEO', 'sphere_map.npz')); Xh, F, S = geo['X'], np.ascontiguousarray(geo['F'], np.int32), geo['S']
mat = np.load(here / args.material); margs = json.loads(str(mat['args']))
sh = Shell(S, F, mat['Gbar'], mat['thbar'], h=margs.get('h', 0.02), pe=float(mat['pe']))
sh.calibrate_bending(S / np.linalg.norm(S, axis=1).mean()); sh.Vstar = float(mat['Vstar']); sh.Pi = float(mat['Pi'])
sh.dhat, sh.kappa, sh.rc = float(mat['hs']), float(mat['kappa_s']), float(mat['rc']); sh.local_ranges((Xh, S), sh.dhat)
if 'cap_far' in mat.files and int(mat['cap_far']):
    sh.cap_far(True)
rel = np.load(here / f'release_{args.tag}.npz'); ramp = json.loads(str(rel['args']))['ramp']
t, X = float(rel['t'][args.nb]), rel['X'][args.nb]; a = min(t / ramp, 1.0) if ramp > 0 else 1.0
sh.set_rest(matpow_gram(gram(S, F), mat['Gbar'], a), (1 - a) * dihedral(S, sh.H) + a * mat['thbar']); sh.set_kb()
nv, nf = len(Xh), len(F); Mw = np.repeat(sh.mass, 3)
Kf = (sh.hessian(X, project=False) + sh.gas_hessV(X)).tocsr(); c, uu = sh.gas_rank1(X)
cen = X.mean(0); R6 = []
for d in range(3):
    t_ = np.zeros((nv, 3)); t_[:, d] = 1; R6.append(t_.ravel())
for d in range(3):
    a_ = np.zeros(3); a_[d] = 1; R6.append(np.cross(a_, X - cen).ravel())
R6 = np.linalg.qr(np.array(R6).T)[0]; P = lambda z: z - R6 @ (R6.T @ z)
sig = 1e-6 * abs(eigsh(Kf, k=1, which='LA', return_eigenvectors=False, tol=1e-3)[0])
while (fs := factor((Kf + sig * diags(np.ones(3 * nv))).tocsc())) is None:
    sig *= 3
def op(z):
    z = P(z); y = fs.solve(z)
    if c:
        z2 = fs.solve(uu); y = y - c * (uu @ y) / (1 + c * (uu @ z2)) * z2
    return P(y)
mu, V = eigsh(LinearOperator(Kf.shape, matvec=op, dtype=float), k=args.k, which='LA', tol=1e-6)
om = 1 / mu - sig; o = np.argsort(om); om, V = om[o], V[:, o]
g = sh.energy(X, True)[1]; dX = (Xh - X).ravel()
if args.highpass:
    from scipy.sparse import coo_matrix as _coo
    E_ = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    Adj = _coo((np.ones(2 * len(E_)), (np.r_[E_[:, 0], E_[:, 1]], np.r_[E_[:, 1], E_[:, 0]])), shape=(nv, nv)).tocsr()
    Avg = (Adj.multiply(1 / np.asarray(Adj.sum(1)))).tocsr(); dd = dX.reshape(-1, 3); sm = dd.copy()
    for _ in range(args.highpass):
        sm = 0.5 * sm + 0.5 * (Avg @ sm)
    dX = (dd - sm).ravel()
    print(f'high-pass relief ({args.highpass} smoothing rounds): rms {np.sqrt((dX ** 2).reshape(-1, 3).sum(1).mean()):.4f} of the full {np.sqrt(((Xh - X) ** 2).sum(1).mean()):.4f}')
# Zeeman basis for unit fields along x, y, z at X: projected force on a mode = -(Z^T psi) . M
zr = (3 * F[:, None, :, None] + np.arange(3)[None, None, None, :]).reshape(nf, 1, 9).repeat(3, 1)
from scipy.sparse import coo_matrix
zc = np.broadcast_to((3 * np.arange(nf)[:, None] + np.arange(3)[None, :])[:, :, None], (nf, 3, 9))
Zax = []
for e in np.eye(3):
    zb = np.zeros((nf, 3, 9)); B = np.ascontiguousarray(args.bmag * e)
    mlib.zeeman_basis(nv, ptr(np.ascontiguousarray(X)), ptr(F), nf, ptr(np.arange(nf, dtype=np.int32)), ptr(B), ptr(zb), 8)
    Zax.append(coo_matrix((zb.ravel(), (zr.ravel(), zc.ravel())), shape=(3 * nv, 3 * nf)).tocsr())
G = mat['Gbar']; Abar = 0.5 * np.sqrt(G[:, 0] * G[:, 2] - G[:, 1] ** 2); cap = 6.5e-3
print(f'snapshot {args.nb}: t {t:.4f}, a {a:.4f}; {int((om < 0).sum())} of {args.k} modes unstable, omega {np.round(om[:6], 5).tolist()} ...')
keep_v, keep_e, info = [], [], []
for k in range(args.k):
    if om[k] >= 0:
        continue
    psi = V[:, k]; amp = (psi.reshape(-1, 3) ** 2).sum(1) * sh.mass; o_ = np.argsort(-amp); cs = np.cumsum(amp[o_]) / amp.sum()
    Sv = o_[:np.searchsorted(cs, 0.9) + 1]; idx = (3 * Sv[:, None] + np.arange(3)).ravel()
    cl = (psi[idx] * Mw[idx]) @ dX[idx] / np.sqrt((psi[idx] ** 2 * Mw[idx]).sum() * (dX[idx] ** 2 * Mw[idx]).sum())
    if abs(cl) < args.cmin:
        continue
    s = np.sign(cl); psi = s * psi / np.linalg.norm(psi); f0 = psi @ (-g)
    best = []
    for ax in range(3):
        Tb = -(Zax[ax].T @ psi).reshape(nf, 3); fmax = cap * (Abar * np.linalg.norm(Tb, axis=1)).sum()   # largest |psi.F_Z| within the cap
        best.append(fmax)
    ax = int(np.argmax(best)); loc = (amp / amp.sum()) @ Xh
    info.append((k, om[k], abs(cl), len(Sv), loc, f0, best[ax], 'xyz'[ax]))
    keep_v.append(psi / (args.safety * max(abs(f0), 1e-12))); keep_e.append(np.eye(3)[ax])
    print(f'  mode {k:2d}: omega {om[k]:+.4f}, local overlap {abs(cl):.2f} on {len(Sv)} vertices centered at {np.round(loc, 2).tolist()}; '
          f'force along it now {f0:+.2e}; largest pulse projection within the cap {best[ax]:.2e} (field along {"xyz"[ax]}) '
          f'{"OK" if best[ax] > args.safety * abs(f0) else "TOO WEAK"}')
if args.combined:
    U = V[:, om < 0]; Uw = U * Mw[:, None]
    coef = np.linalg.solve(U.T @ Uw, Uw.T @ dX); vc = U @ coef                     # M-orthogonal projection of X*-X on the unstable span
    share = np.sqrt((vc ** 2 * Mw).sum() / (dX ** 2 * Mw).sum()); vc /= np.linalg.norm(vc); f0 = vc @ (-g)
    best = [cap * (Abar * np.linalg.norm((-(Zax[ax].T @ vc)).reshape(nf, 3), axis=1)).sum() for ax in range(3)]; ax = int(np.argmax(best))
    print(f'combined target: {U.shape[1]} unstable modes carry {share:.3f} of the way to the head (M-norm); force along it now {f0:+.2e}; '
          f'largest pulse projection within the cap {best[ax]:.2e} (field along {"xyz"[ax]})')
    keep_v = [vc / (args.safety * max(abs(f0), 1e-12))]; keep_e = [np.eye(3)[ax]]; info = [(0, om[0], share, len(U), None, f0, best[ax], 'xyz'[ax])]
np.savez_compressed(here / f'tilt_{args.tag}.npz', X=np.repeat(X[None], len(keep_v), 0), v=np.array(keep_v), bdir=np.array(keep_e),
                    Bmag=np.full(len(keep_v), args.bmag), t=t, a=a, nb=args.nb, info=np.array([[i[0], i[1], i[2], i[3], i[5], i[6]] for i in info]))
print(f'{len(keep_v)} deciding modes written to tilt_{args.tag}.npz')
