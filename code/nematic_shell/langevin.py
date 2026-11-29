"""Overdamped Langevin dynamics of the programmed shell with an effective temperature Theta(t):
    M dX = -grad H(X; a(t)) dt + sqrt(2 Theta(t) M) dW.
Drift-implicit Euler: each step minimizes H(Y) + |Y - X^n - dW_n|_M^2 / (2 dt), dW_n = sqrt(2 Theta dt / m_i) eta_i,
by Newton iterations (Cholesky of M/dt + Hessian) started from X^n; steric contact, Hebbian contacts and
gas as in release.py; a trial state with a self-intersection is rejected. A step that is not locally convex, or
whose Newton iteration fails, is replaced by two steps of half the length with fresh noise. The implicit drift damps
the fluctuations of modes stiffer than m/dt (their equilibrium amplitude sqrt(Theta/k) is tiny anyway).
Protocols:
  melt    start at the head, programme fully on (a = 1); Theta follows a ladder of levels (--ladder "T1:d1,T2:d2,...")
  anneal  start at the stress-free sphere; programme ramped on over --ramp (uniform, or staged with --stages);
          Theta(t) = theta0 * max(0, 1 - t / --cool) (linear cooling of the effective temperature)
States are recorded every --save_every steps (float32) with t, Theta, a, energy, D/R, for later use as corruption
trajectories (generative time reversal).
Usage: python langevin.py MATERIAL.npz TAG --protocol melt --ladder 1e-8:200,1e-7:200 --dt 1 --seed 0
       python langevin.py MATERIAL.npz TAG --protocol anneal --ramp 10 --theta0 1e-5 --cool 20 --tmax 200 --dt 0.05
"""
import os, argparse, json, time
import numpy as np
from scipy.sparse import diags
from shellmodel import Shell, gram, dihedral, matpow_gram, registered_rms, here
from spchol import factor

ap = argparse.ArgumentParser()
ap.add_argument('material'); ap.add_argument('tag')
ap.add_argument('--protocol', choices=['melt', 'anneal'], required=True)
ap.add_argument('--ladder', default='1e-8:200,1e-7:200,1e-6:200,1e-5:200,1e-4:200')
ap.add_argument('--ramp', type=float, default=10.0); ap.add_argument('--stages', default=None)
ap.add_argument('--theta0', type=float, default=1e-5); ap.add_argument('--cool', type=float, default=20.0)
ap.add_argument('--tmax', type=float, default=200.0); ap.add_argument('--dt', type=float, default=1.0)
ap.add_argument('--save_every', type=int, default=1); ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()
rng = np.random.default_rng(args.seed)

geo = np.load(here / os.environ.get('SCULPT_GEO', 'sphere_map.npz')); Xh, F, S = geo['X'], geo['F'], geo['S']
mat = np.load(here / args.material); margs = json.loads(str(mat['args']))
sh = Shell(S, F, mat['Gbar'], mat['thbar'], h=margs['h'], pe=float(mat['pe'])); sh.calibrate_bending(S / np.linalg.norm(S, axis=1).mean())
sh.Vstar = float(mat['Vstar']); sh.Pi = float(mat['Pi']); sh.dhat, sh.kappa, sh.rc = float(mat['hs']), float(mat['kappa_s']), float(mat['rc'])
if np.abs(mat['xi']).max() > 0:
    sh.xi = np.ascontiguousarray(mat['xi'])
sh.local_ranges((Xh, S), sh.dhat)
if 'cap_far' in mat.files and int(mat['cap_far']):
    sh.cap_far(True)
if 'mfaces' in mat.files and len(mat['mfaces']):
    sh.set_magnets(mat['mfaces'], mat['M'], rc=float(mat['mrc']))
Gs, Gp, ths, thp = gram(S, F), mat['Gbar'], dihedral(S, sh.H), mat['thbar']
STG = np.load(here / args.stages) if args.stages else None
Req = np.sqrt(sh.Abar.sum() / (4 * np.pi)); M = np.repeat(sh.mass, 3)
area = 0.5 * np.linalg.norm(np.cross(Xh[F[:, 1]] - Xh[F[:, 0]], Xh[F[:, 2]] - Xh[F[:, 0]]), axis=1)
wv = np.bincount(F.ravel(), weights=np.repeat(area / 3, 3)); wv /= wv.sum()
log = open(here / 'logs' / f'langevin_{args.tag}.log', 'w')


def say(s):
    print(s, flush=True); log.write(s + '\n'); log.flush()


if args.protocol == 'melt':
    levels = [(float(a.split(':')[0]), float(a.split(':')[1])) for a in args.ladder.split(',')]
    bounds = np.cumsum([d for _, d in levels]); tmax = bounds[-1]
    def theta_of(t):
        k = min(np.searchsorted(bounds, t, side='right'), len(levels) - 1); return levels[k][0]
    def act_of(t):
        return 1.0
else:
    tmax = args.tmax
    def theta_of(t):
        return args.theta0 * max(0.0, 1 - t / args.cool)
    def act_of(t):
        return min(t / args.ramp, 1.0)

cur_a = [None]


def activate(a):
    if cur_a[0] == a:
        return
    cur_a[0] = a
    if STG is None:
        sh.set_rest(matpow_gram(Gs, Gp, a), (1 - a) * ths + a * thp)
    else:
        w = float(STG['width']); af = np.clip((a - STG['s0_face']) / w, 0, 1); ah = np.clip((a - STG['s0_hinge']) / w, 0, 1)
        sh.set_rest(matpow_gram(Gs, Gp, af), (1 - ah) * ths + ah * thp)
    sh.set_kb()


def step(X, dt, theta):
    """one drift-implicit Euler-Maruyama step; returns the new state or None"""
    dW = (np.sqrt(2 * theta * dt / M) * rng.standard_normal(M.size)).reshape(-1, 3) if theta > 0 else 0.0
    C = X + dW; D = M / dt
    def phi(Z):
        e = sh.energy(Z)
        return np.inf if (not np.isfinite(e) or sh.crossings(Z) > 0) else e + 0.5 * (D * ((Z - C).ravel()) ** 2).sum()
    Y = X.copy(); val = phi(Y)                   # start from X: stiff modes absorb the kick within the step
    r0 = None
    for it in range(40):
        E, g, _ = sh.energy(Y, True); r = g + D * (Y - C).ravel(); rn = np.linalg.norm(r)
        r0 = rn if r0 is None else r0
        if it > 0 and rn <= 1e-7 * r0 + 1e-14:
            return Y
        f_ = factor((sh.hessian(Y, project=False) + sh.gas_hessV(Y) + diags(D)).tocsc())
        if f_ is None:
            return None
        c, u = sh.gas_rank1(Y); z = f_.solve(-r)
        if c:
            z2 = f_.solve(u); z = z - c * (u @ z) / (1 + c * (u @ z2)) * z2
        sl = r @ z; s = 1.0
        for _ in range(30):
            Z = Y + s * z.reshape(-1, 3); vz = phi(Z)
            if vz <= val + 1e-4 * s * sl:
                break
            s *= 0.5
        else:
            return Y if rn <= 1e-5 * r0 else None
        Y, val = Z, vz
    return None


X = (Xh if args.protocol == 'melt' else S).copy(); t = 0.0; activate(act_of(0.0))
say(f'langevin {args.tag}: {args.protocol}, material {args.material}, dt {args.dt}, seed {args.seed}, '
    + (f'ladder {args.ladder}' if args.protocol == 'melt' else f'ramp {args.ramp}, theta0 {args.theta0}, cooling over {args.cool}, stages {args.stages}'))
T_, X_, TH_, A_, E_, D_ = [], [], [], [], [], []
t0 = time.time(); n = 0
while t < tmax - 1e-12:
    th = theta_of(t); a = act_of(t); activate(a)
    def advance(X, dt, depth=0):
        Y = step(X, dt, th)
        if Y is not None:
            return Y, 1
        if depth >= 12:
            raise RuntimeError(f'step failed at t {t}')
        Y, k1 = advance(X, dt / 2, depth + 1); Y, k2 = advance(Y, dt / 2, depth + 1)
        return Y, k1 + k2
    dt = min(args.dt, tmax - t)
    X, nsub = advance(X, dt); t += dt; n += 1
    if n % args.save_every == 0 or t >= tmax - 1e-12:
        E = sh.energy(X); D = registered_rms(X, Xh, wv) / Req
        T_.append(t); X_.append(X.astype(np.float32)); TH_.append(th); A_.append(a); E_.append(E); D_.append(D)
        if n % (20 * args.save_every) == 0 or t >= tmax - 1e-12:
            say(f'  t {t:.2f}: Theta {th:.1e}, a {a:.2f}, H {E:.5e}, D/R {D:.4f}, crossings {sh.crossings(X)}, substeps {nsub}, {time.time() - t0:.0f}s')
            np.savez_compressed(here / f'langevin_{args.tag}.npz', t=np.array(T_), X=np.array(X_), theta=np.array(TH_), a=np.array(A_),
                                E=np.array(E_), D=np.array(D_), args=json.dumps(vars(args)))
say(f'final: t {t:.2f}, D/R {D_[-1]:.5f}, {time.time() - t0:.0f}s')
np.savez_compressed(here / f'langevin_{args.tag}.npz', t=np.array(T_), X=np.array(X_), theta=np.array(TH_), a=np.array(A_),
                    E=np.array(E_), D=np.array(D_), args=json.dumps(vars(args)))
