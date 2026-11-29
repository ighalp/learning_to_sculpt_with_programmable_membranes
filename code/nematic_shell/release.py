"""Release of the programmed nematic shell from the stress-free sphere (overdamped dynamics M dX/dt = -grad H).

At t = 0 the shell is the sphere of sphere_map.npz, stress free under its preparation metric. Activation switches
the programmed metric and rest angles on: instantly (quench, default) or along a ramp a(t) = min(t / T_RAMP, 1),
which interpolates the principal stretches geometrically and the rest angles linearly between sphere and program.
The material file (inverse_design.py) also carries the gas (Pi, pe), the steric range and stiffness and the Hebbian
face charges xi; steric and Hebbian contact act throughout (they do not depend on activation).
Integration: backward Euler, each step solved by Newton iterations started from the current state: sparse
Cholesky (Accelerate) of M/dt + exact Hessian (gas rank-one term by Sherman-Morrison); when that matrix is not
positive definite (a buckling instability faster than 1/dt), the step is rejected and dt reduced. Newton has
converged when the residual is below 1e-7 of its value at the start of the step. Armijo line search on the incremental potential
Phi(Y) = H(Y) + |Y - X|_M^2 / (2 dt); a trial state with a transverse self-intersection is rejected (the steric
barrier diverges at contact, so a continuous path cannot cross; the check prevents a discrete step from jumping).
Step size by step doubling: one step of dt against two of dt/2, accepted when the largest vertex difference is
below TOL (fraction of the area-equivalent radius). No area floor or other acceptance rule enters.
--guide K_G adds a temporary scaffold (K_G/2) sum_i m_i |X_i - X*_i|^2 toward the head until --guide_until
(default: the end of the ramp); afterwards only the forces of the shell act (test of the basin of the head).
--start head --frm DESIGNED.npz --ramp T turns the material slowly from the designed programme (in equilibrium at
the head) into MATERIAL, so the shell follows the nearest ground state of the restricted programme.
Usage: python release.py MATERIAL.npz OUT_TAG [--h 0.02] [--pe 0.1] [--tol 2e-3] [--tmax 1e5] [--ramp 0]
"""
import os, argparse, time, json
import numpy as np
from scipy.sparse import diags
from spchol import factor
from shellmodel import Shell, gram, dihedral, matpow_gram, registered_rms, here

ap = argparse.ArgumentParser()
ap.add_argument('material'); ap.add_argument('tag')
ap.add_argument('--h', type=float, default=None); ap.add_argument('--pe', type=float, default=None)
ap.add_argument('--tol', type=float, default=2e-3); ap.add_argument('--tmax', type=float, default=1e5)
ap.add_argument('--ramp', type=float, default=0.0); ap.add_argument('--dt0', type=float, default=1e-6)
ap.add_argument('--maxsteps', type=int, default=20000)
ap.add_argument('--save_dt', type=float, default=0.0, help='save a snapshot at least every save_dt (bifurcation analysis)')
ap.add_argument('--start', choices=['sphere', 'head'], default='sphere')
ap.add_argument('--field', default=None, help='uniform external field Bx,By,Bz (target-blind control)')
ap.add_argument('--field_on', type=float, default=0.0); ap.add_argument('--field_off', type=float, default=1e30)
ap.add_argument('--field_up', type=float, default=0.0, help='linear rise time of the field from field_on')
ap.add_argument('--field_ramp', type=float, default=0.0, help='linear switch-off time after field_off')
ap.add_argument('--stages', default=None, help='per-face and per-hinge onsets (staging.py): patch-specific activation')
ap.add_argument('--guide', type=float, default=0.0, help='stiffness k_g of a temporary scaffold toward the head')
ap.add_argument('--guide_until', type=float, default=None, help='time at which the scaffold is removed (default: end of the ramp)')
ap.add_argument('--init_noise', type=float, default=0.0, help='rms normal displacement of the start sphere, in units of R (smoothed random field)')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--from_snap', default=None, help='TAG:N start from snapshot N of release_TAG.npz (state and time)')
ap.add_argument('--resume', action='store_true', help='continue from the last saved state of this tag')
ap.add_argument('--frm', default=None, help='material whose rest data are the activation start (default: the stress-free sphere)')
args = ap.parse_args()

geo = np.load(here / os.environ.get('SCULPT_GEO', 'sphere_map.npz')); Xh, F, S = geo['X'], geo['F'], geo['S']
mat = np.load(here / args.material)
Gprog, thprog = mat['Gbar'], mat['thbar']
Gs = gram(S, F)
margs = json.loads(str(mat['args'])) if 'args' in mat.files else {}
h = args.h if args.h is not None else margs.get('h', 0.02)
pe = args.pe if args.pe is not None else float(mat['pe']) if 'pe' in mat.files else 0.1
sh = Shell(S, F, Gprog, thprog, h=h, pe=pe)
sh.calibrate_bending(S / np.linalg.norm(S, axis=1).mean())
sh.Vstar = float(mat['Vstar']) if 'Vstar' in mat.files else sh.volume(Xh)
sh.Pi = float(mat['Pi']) if 'Pi' in mat.files else pe
if 'hs' in mat.files:
    sh.dhat, sh.kappa, sh.rc = float(mat['hs']), float(mat['kappa_s']), float(mat['rc'])
    sh.local_ranges((Xh, S), sh.dhat)
if 'xi' in mat.files and np.abs(mat['xi']).max() > 0:
    sh.xi = np.ascontiguousarray(mat['xi'], float)
if 'mfaces' in mat.files and len(mat['mfaces']):
    sh.set_magnets(mat['mfaces'], mat['M'], rc=float(mat['mrc']))
if 'cap_far' in mat.files and int(mat['cap_far']):
    sh.cap_far(True)
B0 = np.array([float(v) for v in args.field.split(',')]) if args.field else np.zeros(3)


def field_at(t):
    if not args.field or t < args.field_on:
        return np.zeros(3)
    if t <= args.field_off:
        return B0 * (min(1.0, (t - args.field_on) / args.field_up) if args.field_up > 0 else 1.0)
    if args.field_ramp > 0 and t < args.field_off + args.field_ramp:
        return B0 * (1 - (t - args.field_off) / args.field_ramp)
    return np.zeros(3)
args.h, args.pe = h, pe
thsph = dihedral(S, sh.H)
if args.frm:
    m0 = np.load(here / args.frm); Gs = m0['Gbar']; thsph = m0['thbar']
Req = np.sqrt(sh.Abar.sum() / (4 * np.pi))
w = np.bincount(F.ravel(), weights=np.repeat(0.5 * np.linalg.norm(np.cross(Xh[F[:, 1]] - Xh[F[:, 0]], Xh[F[:, 2]] - Xh[F[:, 0]]), axis=1) / 3, 3))
w /= w.sum()
M = np.repeat(sh.mass, 3)
log = open(here / 'logs' / f'release_{args.tag}.log', 'a' if args.resume else 'w')


def say(s):
    print(s, flush=True); log.write(s + '\n'); log.flush()


STG = np.load(here / args.stages) if args.stages else None


def activate(t):
    a = 1.0 if args.ramp <= 0 else min(t / args.ramp, 1.0)
    if STG is None:
        sh.set_rest(matpow_gram(Gs, Gprog, a), (1 - a) * thsph + a * thprog); sh.set_kb()
        return a
    # staged annealing: patch-specific onsets along the common cooling progress a
    w = float(STG['width']); af = np.clip((a - STG['s0_face']) / w, 0, 1); ah = np.clip((a - STG['s0_hinge']) / w, 0, 1)
    sh.set_rest(matpow_gram(Gs, Gprog, af), (1 - ah) * thsph + ah * thprog); sh.set_kb()
    return a


guide_on = False                                  # temporary scaffold (k_g/2) sum m_i |X_i - X*_i|^2, removed at guide_until
KG = np.repeat(sh.mass, 3) * args.guide


def scaffold(Z):
    if not guide_on:
        return 0.0, 0.0
    d = (Z - Xh).ravel(); return 0.5 * (KG * d * d).sum(), KG * d


def be_step(X, dt):
    """one backward Euler step; returns the new state or None (Newton failure)"""
    Y = X.copy(); D = M / dt + (KG if guide_on else 0.0)   # the scaffold Hessian is diagonal: folded into D below
    Dd = M / dt
    def phi(Z):
        E = sh.energy(Z) + scaffold(Z)[0]
        if not np.isfinite(E) or sh.crossings(Z) > 0:
            return np.inf
        return E + 0.5 * (Dd * ((Z - X).ravel()) ** 2).sum()
    val = phi(Y); r0 = None
    for it in range(40):
        E, g, V = sh.energy(Y, True); r = g + scaffold(Y)[1] + Dd * (Y - X).ravel(); rn = np.linalg.norm(r)
        if r0 is None:
            r0 = rn                                   # residual at the start of the step (the force at X)
        if it > 0 and rn <= 1e-7 * r0 + 1e-14:
            return Y, it
        c, u = sh.gas_rank1(Y)
        f_ = factor((sh.hessian(Y, project=False) + sh.gas_hessV(Y) + diags(D)).tocsc())
        if f_ is None:
            # M/dt + Hessian not positive definite: the step is longer than the growth time of a local instability
            # (buckling); backward Euler needs a locally convex step, so the step is rejected and dt reduced
            return None, f'not locally convex at iteration {it}'
        z1 = f_.solve(-r)
        if c:
            z2 = f_.solve(u); z1 = z1 - c * (u @ z1) / (1 + c * (u @ z2)) * z2
        slope = r @ z1
        if not (slope < 0 and np.isfinite(slope)):
            return None, f'no descent direction at iteration {it}, |r|/|r0| {rn / r0:.1e}'
        d = z1.reshape(-1, 3)
        s = 1.0
        for _ in range(30):
            Z = Y + s * d; vz = phi(Z)
            if vz <= val + 1e-4 * s * slope:
                break
            s *= 0.5
        else:
            # line search stalled: accept when the residual is already at the round-off level of this step
            return (Y, it) if rn <= 1e-5 * r0 else (None, f'line search failed at iteration {it}, |r|/|r0| {rn / r0:.1e}')
        if np.abs(Z - Y).max() < 1e-14:
            return Z, it
        Y, val = Z, vz
    return None, f'40 iterations, |r|/|r0| {rn / r0:.1e}'


X = (S if args.start == 'sphere' else Xh).copy(); t = 0.0; dt = args.dt0; a = activate(0.0); sh.Bfield = field_at(0.0); work = 0.0
if args.init_noise > 0:
    rng = np.random.default_rng(args.seed); nrm_ = X / np.linalg.norm(X - X.mean(0), axis=1)[:, None]
    E_ = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    from scipy.sparse import coo_matrix as _coo
    Adj = _coo((np.ones(2 * len(E_)), (np.r_[E_[:, 0], E_[:, 1]], np.r_[E_[:, 1], E_[:, 0]])), shape=(len(X),) * 2).tocsr()
    Avg = Adj.multiply(1 / np.asarray(Adj.sum(1))).tocsr(); h_ = rng.standard_normal(len(X))
    for _ in range(10):
        h_ = 0.5 * h_ + 0.5 * (Avg @ h_)
    h_ *= args.init_noise * Req / np.sqrt((h_ ** 2).mean()); X = X + h_[:, None] * (X - X.mean(0)) / np.linalg.norm(X - X.mean(0), axis=1)[:, None]
if args.from_snap:
    _tg, _n = args.from_snap.split(':'); _z = np.load(here / f'release_{_tg}.npz'); X = _z['X'][int(_n)].copy(); t = float(_z['t'][int(_n)])
    a = activate(t); sh.Bfield = field_at(t); dt = 1e-4
guide_on = args.guide > 0 and t < (args.guide_until if args.guide_until is not None else args.ramp)
E0 = sh.energy(X)
say(f'release {args.tag}: material {args.material}, h {args.h} (B {sh.B:.3e}), pe {args.pe}, Pi {sh.Pi}, V* {sh.Vstar:.4f}, '
    f'steric range {sh.dhat} kappa {sh.kappa}, Hebbian {"on" if sh.xi is not None else "off"} (rc {sh.rc}), '
    f'tol {args.tol} R, ramp {args.ramp}, scaffold k_g {args.guide} until t {(args.guide_until if args.guide_until is not None else args.ramp)}; R_eq {Req:.4f}; start D/R {registered_rms(X, Xh, w) / Req:.4f}, H {E0:.4f}')
snaps_t, snaps_X = [0.0], [X.copy()]; rows = []; nsave = 0; t_next_save = 1e-3; t0 = time.time()
if args.resume:
    z = np.load(here / f'release_{args.tag}.npz'); snaps_t, snaps_X, rows = list(z['t']), list(z['X']), [list(r_) for r_ in z['log']]
    t = float(snaps_t[-1]); X = snaps_X[-1].copy(); dt = float(rows[-1][10]) if rows else args.dt0; t_next_save = (min(t * 1.25, t + args.save_dt) if args.save_dt > 0 else t * 1.25)
    if args.ramp > 0 and t < args.ramp:
        a = activate(t)
    elif args.ramp > 0:
        a = activate(args.ramp)
    guide_on = args.guide > 0 and t < (args.guide_until if args.guide_until is not None else args.ramp)
    say(f'  resumed at t {t:.4e} (a {a:.2f}), scaffold {"on" if guide_on else "off"}')
for step in range(1, args.maxsteps + 1):
    if args.ramp > 0:
        dt = min(dt, max(args.ramp / 50, 1e-6)) if t < args.ramp else dt
    Y1, why = be_step(X, dt); Y2 = None
    if Y1 is not None:
        Yh, why = be_step(X, dt / 2)
        if Yh is not None:
            Y2, why = be_step(Yh, dt / 2)
    if Y1 is None or Y2 is None:
        dt *= 0.25; say(f'  Newton failure at t {t:.4e} ({why}): dt -> {dt:.3e}')
        if dt < 1e-12:
            say('  dt underflow, stop'); break
        continue
    err = np.linalg.norm(Y1 - Y2, axis=1).max() / Req
    if err > args.tol:
        dt *= max(0.2, 0.9 * np.sqrt(args.tol / err)); continue
    if np.any(sh.Bfield != 0):
        work += sh.zeeman_force(Y2) @ (Y2 - X).ravel()
    X = Y2; t += dt
    sh.Bfield = field_at(t)
    if guide_on and t >= (args.guide_until if args.guide_until is not None else args.ramp):
        guide_on = False; say(f'  scaffold removed at t {t:.4e}; from now on only the forces of the shell act')
    if args.ramp > 0 and a < 1:
        a = activate(t)
    dt *= min(3.0, 0.9 * np.sqrt(args.tol / max(err, 1e-16)))
    E, g, V = sh.energy(X, True)
    force = np.sqrt(((g.reshape(-1, 3) / sh.mass[:, None]) ** 2).sum(1).max())     # largest vertex speed
    if t >= t_next_save or step % 200 == 0:
        D = registered_rms(X, Xh, w) / Req; nc = sh.contacts(X)
        Ar = np.linalg.norm(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]), axis=1) / 2 / sh.Abar
        em, eb, eg, ec, eh = sh.last_parts[:5]
        npst = sh.last_contact[1] if sh.dhat > 0 else 0; nph = sh.last_hebb if sh.xi is not None else 0
        rows.append([t, E, em, eb, eg, D, V / sh.Vstar, force, nc, Ar.min(), dt, ec, eh, npst, nph, work, np.linalg.norm(sh.Bfield)])
        say(f'  t {t:.4e} (step {step}, dt {dt:.2e}){" [scaffold]" if guide_on else ""}: H {E:.5e} (membrane {em:.3e}, bending {eb:.3e}, gas {eg:.2e}, '
            f'steric {ec:.2e} [{npst} pairs], Hebbian {eh:.2e} [{nph} pairs], magnetic {sh.last_parts[5]:.2e}); |B| {np.linalg.norm(sh.Bfield):.0f}, field work {work:.3e}; '
            f'D/R {D:.4f}; V/V* {V / sh.Vstar:.4f}; max speed {force:.2e}; crossings {nc}; min area ratio {Ar.min():.3f}; a {a:.2f}; {time.time() - t0:.0f}s')
        snaps_t.append(t); snaps_X.append(X.copy()); t_next_save = (min(t * 1.25, t + args.save_dt) if args.save_dt > 0 else t * 1.25)
        np.savez_compressed(here / f'release_{args.tag}.npz', t=np.array(snaps_t), X=np.array(snaps_X), log=np.array(rows),
                            args=json.dumps(vars(args)))
    if t >= args.tmax or force < 1e-9:
        say(f'  stop: t {t:.4e}, max speed {force:.2e}'); break
D = registered_rms(X, Xh, w) / Req
say(f'final: t {t:.4e}, H {sh.energy(X):.5e}, D/R {D:.5f}, contacts {sh.contacts(X)}, field work {work:.4e}, {time.time() - t0:.0f}s')
snaps_t.append(t); snaps_X.append(X.copy())
np.savez_compressed(here / f'release_{args.tag}.npz', t=np.array(snaps_t), X=np.array(snaps_X), log=np.array(rows), args=json.dumps(vars(args)))
