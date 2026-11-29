"""Quasistatic continuation of the stored head in the control plane (activation a, field B).

The membrane starts at its stored head (a = 1, B = 0, stable with the field off). The controls change in small
steps along a path; after each step the shell relaxes under its own overdamped dynamics (backward Euler with growing
dt, the slow-protocol limit of release.py) until the largest vertex speed is below SPEED_TOL. At each point we record
the shape (D/R to the head, per-feature distances), the volume, the field work, the lowest Hessian eigenvalues
(translations and the rotations that the field leaves free projected out) and the jump from the previous point.
A fold of the branch shows as the lowest eigenvalue approaching zero followed by a jump.
Path: field raised at a = 1 in NB steps to BMAX, then a lowered to 0 in steps of DA with B held (forward, the
"corruption" process), then the same steps in reverse order (the retrieval schedule run quasistatically).
Usage: python continuation.py MATERIAL.npz TAG --bmax 300 --nb 6 --da 0.1 [--bdir 0,0,1] [--noreverse]
"""
import os, argparse, json, time
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh, LinearOperator
from spchol import factor
from shellmodel import Shell, gram, dihedral, matpow_gram, registered_rms, here

ap = argparse.ArgumentParser(); ap.add_argument('material'); ap.add_argument('tag')
ap.add_argument('--bmax', type=float, default=300.0); ap.add_argument('--nb', type=int, default=6)
ap.add_argument('--da', type=float, default=0.1); ap.add_argument('--bdir', default=None)
ap.add_argument('--speed_tol', type=float, default=1e-6); ap.add_argument('--maxsteps', type=int, default=400)
ap.add_argument('--blist', default=None, help='field values raised in turn at a = 1 (overrides bmax/nb)')
ap.add_argument('--amin', type=float, default=0.0)
ap.add_argument('--noreverse', action='store_true'); ap.add_argument('--noeig', action='store_true')
args = ap.parse_args()
geo = np.load(here / os.environ.get('SCULPT_GEO', 'sphere_map.npz')); Xh, F, S = geo['X'], geo['F'], geo['S']
mat = np.load(here / args.material); Gprog, thprog = mat['Gbar'], mat['thbar']; margs = json.loads(str(mat['args']))
sh = Shell(S, F, Gprog, thprog, h=margs.get('h', 0.02), pe=float(mat['pe']))
sh.calibrate_bending(S / np.linalg.norm(S, axis=1).mean()); sh.Vstar = float(mat['Vstar']); sh.Pi = float(mat['Pi'])
sh.dhat, sh.kappa, sh.rc = float(mat['hs']), float(mat['kappa_s']), float(mat['rc']); sh.local_ranges((Xh, S), sh.dhat)
if np.abs(mat['xi']).max() > 0:
    sh.xi = np.ascontiguousarray(mat['xi'], float)
if 'mfaces' in mat.files and len(mat['mfaces']):
    sh.set_magnets(mat['mfaces'], mat['M'], rc=float(mat['mrc']))
if 'cap_far' in mat.files and int(mat['cap_far']):
    sh.cap_far(True)
bdir = np.array([float(v) for v in args.bdir.split(',')]) if args.bdir else (mat['b'] if 'b' in mat.files else np.array([0, 0, 1.0]))
bdir = bdir / np.linalg.norm(bdir)
Gs, thsph = gram(S, F), dihedral(S, sh.H); nv = len(Xh)
Req = np.sqrt(sh.Abar.sum() / (4 * np.pi)); M = np.repeat(sh.mass, 3)
w = sh.mass / sh.mass.sum()
log = open(here / 'logs' / f'continuation_{args.tag}.log', 'w')


def say(s):
    print(s, flush=True); log.write(s + '\n'); log.flush()


# facial regions (same masks as the release diagnostics if present)
reg = {}  # (regions unused)
try:
    r_ = np.load(here / 'regions.npz'); reg = {k: r_[k] for k in r_.files}
except FileNotFoundError:
    c = Xh.mean(0); ext = Xh.max(0) - Xh.min(0); front = Xh[:, 2] > c[2] + 0.25 * ext[2]
    reg = {'front': front}


def set_controls(a, B):
    sh.set_rest(matpow_gram(Gs, Gprog, a), (1 - a) * thsph + a * thprog); sh.set_kb(); sh.Bfield = B * bdir


def be_step(X, dt):
    Y = X.copy(); Dd = M / dt
    def phi(Z):
        E = sh.energy(Z)
        return np.inf if (not np.isfinite(E) or sh.crossings(Z) > 0) else E + 0.5 * (Dd * ((Z - X).ravel()) ** 2).sum()
    val = phi(Y); r0 = None
    for it in range(40):
        E, g, V = sh.energy(Y, True); r = g + Dd * (Y - X).ravel(); rn = np.linalg.norm(r)
        r0 = rn if r0 is None else r0
        if it > 0 and rn <= 1e-7 * r0 + 1e-14:
            return Y
        c, u = sh.gas_rank1(Y)
        f_ = factor((sh.hessian(Y, project=False) + sh.gas_hessV(Y) + diags(Dd)).tocsc())
        if f_ is None:
            return None
        z1 = f_.solve(-r)
        if c:
            z2 = f_.solve(u); z1 = z1 - c * (u @ z1) / (1 + c * (u @ z2)) * z2
        slope = r @ z1
        if not (slope < 0 and np.isfinite(slope)):
            return None
        d = z1.reshape(-1, 3); s = 1.0
        for _ in range(30):
            Z = Y + s * d; vz = phi(Z)
            if vz <= val + 1e-4 * s * slope:
                break
            s *= 0.5
        else:
            return Y if rn <= 1e-5 * r0 else None
        if np.abs(Z - Y).max() < 1e-14:
            return Z
        Y, val = Z, vz
    return None


def relax(X):
    """overdamped relaxation at fixed controls until the largest vertex speed is below speed_tol"""
    dt = 1e-2; tt = 0.0
    for k in range(args.maxsteps):
        Y = be_step(X, dt)
        if Y is None:
            dt *= 0.25
            if dt < 1e-9:
                return X, tt, np.inf, 'dt underflow'
            continue
        X = Y; tt += dt; dt = min(dt * 3, 1e4)
        g = sh.energy(X, True)[1]; sp = np.sqrt(((g.reshape(-1, 3) / sh.mass[:, None]) ** 2).sum(1).max())
        if sp < args.speed_tol:
            return X, tt, sp, 'converged'
    return X, tt, sp, 'not converged'


def lowest_eigs(X, k=6):
    Kf = (sh.hessian(X, project=False) + sh.gas_hessV(X)).tocsr(); c, uu = sh.gas_rank1(X)
    cen = X.mean(0); R = []
    for d in range(3):
        t_ = np.zeros((nv, 3)); t_[:, d] = 1; R.append(t_.ravel())
    axes = [np.eye(3)[d] for d in range(3)] if not np.any(sh.Bfield != 0) else [bdir]
    for a_ in axes:
        R.append(np.cross(a_, X - cen).ravel())
    R = np.linalg.qr(np.array(R).T)[0]; P = lambda z: z - R @ (R.T @ z)
    lmax = abs(eigsh(Kf, k=1, which='LA', return_eigenvectors=False, tol=1e-3)[0]); sig = 1e-7 * lmax
    while True:
        fs = factor((Kf + sig * diags(np.ones(3 * nv))).tocsc())
        if fs is not None:
            break
        sig *= 3
    def op(z):
        z = P(z); y = fs.solve(z)
        if c:
            z2 = fs.solve(uu); y = y - c * (uu @ y) / (1 + c * (uu @ z2)) * z2
        return P(y)
    mu = eigsh(LinearOperator(Kf.shape, matvec=op, dtype=float), k=k, which='LA', return_eigenvectors=False, tol=1e-6)
    return np.sort(1 / mu - sig)


if args.blist:
    bl = [float(v) for v in args.blist.split(',')]; args.bmax = bl[-1]; path = [(1.0, 0.0)] + [(1.0, b) for b in bl]
else:
    path = [(1.0, args.bmax * i / args.nb) for i in range(args.nb + 1)] if args.bmax > 0 else [(1.0, 0.0)]
na = int(round((1 - args.amin) / args.da))
path += [(1.0 - args.da * j, args.bmax) for j in range(1, na + 1)]
if not args.noreverse:
    path += path[-2::-1]
say(f'continuation {args.tag}: material {args.material}, field direction {bdir}, B_max {args.bmax}, {len(path)} points')
X = Xh.copy(); rows = []; states = []; work = 0.0; t0 = time.time(); Bprev = 0.0; aprev = 1.0
for n, (a, B) in enumerate(path):
    set_controls(a, B)
    # work of the field step at fixed shape (Zeeman energy change), then relaxation (no further field work at fixed B)
    if B != Bprev and sh.mfaces is not None:
        sh.Bfield = Bprev * bdir; e1_ = sh.energy(X); sh.Bfield = B * bdir; work += sh.energy(X) - e1_
    Xp = X.copy(); X, tt, sp, why = relax(X)
    D = registered_rms(X, Xh, w) / Req; jump = registered_rms(X, Xp, w) / Req
    lam = lowest_eigs(X) if not args.noeig else np.full(6, np.nan)
    V = sh.volume(X); E = sh.energy(X); nc = sh.contacts(X)
    rows.append([a, B, D, jump, V / sh.Vstar, E, work, lam[0], lam[1], tt, sp, nc]); states.append(X.copy())
    say(f'  [{n:2d}] a {a:.2f} B {B:6.1f}: D/R {D:.4f}, jump {jump:.4f}, V/V* {V / sh.Vstar:.4f}, H {E:.5e}, work on the field coil dH/dB dB {work:.3e}, '
        f'lowest eigenvalues {np.round(lam[:3], 8).tolist()}, relax time {tt:.2e} ({why}, speed {sp:.1e}), crossings {nc}, {time.time() - t0:.0f}s')
    np.savez_compressed(here / f'continuation_{args.tag}.npz', path=np.array(path[:n + 1]), log=np.array(rows), X=np.array(states),
                        args=json.dumps(vars(args)))
    Bprev, aprev = B, a
say(f'final: D/R back at the start of the controls {rows[-1][2]:.4f}; largest jump {max(r[3] for r in rows):.4f}')
