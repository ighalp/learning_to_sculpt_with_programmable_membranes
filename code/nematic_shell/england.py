"""Locally driven ordering of the programmed membrane (after Bisker and England, PNAS 115, E10531 (2018)).

Each triangle t carries an internal state alpha_t in {0, ..., m}: 0 is the isotropic state (rest shape = its sphere
triangle), alpha >= 1 selects stored programme alpha (rest metric Gbar^alpha_t). A hinge takes the mean of the rest
angles of the states of its two faces. The positions move by overdamped dynamics (backward Euler, as in
release.py/langevin.py; optional mechanical noise THETA_M) at the current rest data. Between mechanical steps,
internal-state flips are attempted at rate NU per face per unit time: a random face proposes a different state;
    dE = [elastic energy of the face and its three hinges in the new state - in the old state] (current positions)
         - mu_N(t) * Abar_t * ([new state ordered] - [old state ordered]),
the ordering free energy mu_N(t) rising on cooling (linear ramp from MU0 to MU1 over RAMP). Acceptance
    q = min(1, exp(-dE / THETA_S + b)),  b = +DMU if the new state is shared by >= 2 of the 3 edge neighbours,
                                          b = -DMU if the old state is shared by >= 2 neighbours (and the new is not),
                                          b = 0 otherwise.
DMU = 0 obeys detailed balance (equilibrium nucleation and growth of nematic order); DMU > 0 is the local,
target-agnostic self-healing drive of Bisker and England, which breaks detailed balance. Entropy production
sigma = sum of b over accepted flips; the work supplied by the drive is THETA_S * sigma.
Usage: python england.py TAG --dmu 2 --theta_s 2e-4 --mu0 -0.5 --mu1 2 --ramp 10 --tmax 30 --nu 1 --dt 0.05 --seed 0
"""
import argparse, json, time
import numpy as np
from scipy.sparse import diags
from shellmodel import Shell, gram, inv_gram, dihedral, registered_rms, here
from spchol import factor

ap = argparse.ArgumentParser(); ap.add_argument('tag')
ap.add_argument('--programmes', default='material_hg_t0.npz', help='comma-separated stored programmes (states 1..m)')
ap.add_argument('--dmu', type=float, default=2.0); ap.add_argument('--theta_s', type=float, default=2e-4)
ap.add_argument('--theta_m', type=float, default=0.0)
ap.add_argument('--mu0', type=float, default=-0.5); ap.add_argument('--mu1', type=float, default=2.0)
ap.add_argument('--ramp', type=float, default=10.0); ap.add_argument('--tmax', type=float, default=30.0)
ap.add_argument('--nu', type=float, default=1.0); ap.add_argument('--dt', type=float, default=0.05)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--save_every', type=int, default=10)
args = ap.parse_args(); rng = np.random.default_rng(args.seed)

geo = np.load(here / 'sphere_map.npz'); Xh, F, S = geo['X'], np.ascontiguousarray(geo['F'], np.int32), geo['S']
progs = [np.load(here / p) for p in args.programmes.split(',')]; m0 = progs[0]; margs = json.loads(str(m0['args']))
sh = Shell(S, F, m0['Gbar'], m0['thbar'], h=margs['h'], pe=float(m0['pe'])); sh.calibrate_bending(S / np.linalg.norm(S, axis=1).mean())
sh.Vstar = float(m0['Vstar']); sh.Pi = float(m0['Pi']); sh.dhat, sh.kappa, sh.rc = float(m0['hs']), float(m0['kappa_s']), float(m0['rc'])
if np.abs(m0['xi']).max() > 0:
    sh.xi = np.ascontiguousarray(m0['xi'])
sh.local_ranges((Xh, S), sh.dhat)
KB = sh.kb.copy()                                     # bending stiffness fixed (from the programme), as in release.py
nf, ne = len(F), sh.ne; H = sh.H
G_states = [gram(S, F)] + [p['Gbar'] for p in progs]                    # (m+1) x nf x 3
TH_states = [dihedral(S, H)] + [p['thbar'] for p in progs]              # (m+1) x ne
GI = []; DG = []; WF = []
for G in G_states:
    gi, d = inv_gram(G); GI.append(gi); DG.append(d); WF.append(0.25 * np.sqrt(d))   # w = Abar/2 = sqrt(det)/4
GI, DG, WF = np.array(GI), np.array(DG), np.array(WF)
Aord = 0.5 * np.sqrt(DG[1])                                              # rest area used in the ordering free energy
# topology: faces of each hinge, hinges of each face, edge neighbours of each face
fo = {}
for t, f in enumerate(F):
    for k in range(3):
        fo[(f[k], f[(k + 1) % 3])] = t
HF = np.array([[fo[(i, j)], fo[(j, i)]] for i, j, k, l in H])           # faces a (i, j, k) and b (j, i, l) of each hinge
FH = [[] for _ in range(nf)]
for e, (a, b) in enumerate(HF):
    FH[a].append(e); FH[b].append(e)
FH = np.array(FH); NB = np.where(HF[FH, 0] == np.arange(nf)[:, None], HF[FH, 1], HF[FH, 0])   # (nf, 3)
alpha = np.zeros(nf, np.int64)


def rest_data(al):
    Gb = G_states_arr[al, np.arange(nf)]
    th = 0.5 * (TH_arr[al[HF[:, 0]], np.arange(ne)] + TH_arr[al[HF[:, 1]], np.arange(ne)])
    return Gb, th


G_states_arr = np.array(G_states); TH_arr = np.array(TH_states)


def apply_states():
    Gb, th = rest_data(alpha); sh.set_rest(Gb, th); sh.kb = KB


def face_energy(t, st, X, G_cur, theta_cur):
    """membrane energy of face t in state st plus its three hinges (rest angles with t in state st)"""
    g = G_cur[t]; gi = GI[st, t]
    det = g[0] * g[2] - g[1] ** 2
    Em = WF[st, t] * (gi[0] * g[0] + 2 * gi[1] * g[1] + gi[2] * g[2] + DG[st, t] / det - 3)
    Eb = 0.0
    for e in FH[t]:
        a, b = HF[e]; sa = st if a == t else alpha[a]; sb = st if b == t else alpha[b]
        tb = 0.5 * (TH_arr[sa, e] + TH_arr[sb, e]); c2 = np.cos(0.5 * tb) ** 2
        q = (2 * np.tan(0.5 * theta_cur[e]) - 2 * np.tan(0.5 * tb)) * c2
        Eb += KB[e] * q * q
    return Em + Eb


Req = np.sqrt(0.5 * np.sqrt(DG[1]).sum() / (4 * np.pi)); M = np.repeat(sh.mass, 3)
area = 0.5 * np.linalg.norm(np.cross(Xh[F[:, 1]] - Xh[F[:, 0]], Xh[F[:, 2]] - Xh[F[:, 0]]), axis=1)
wv = np.bincount(F.ravel(), weights=np.repeat(area / 3, 3)); wv /= wv.sum()
log = open(here / 'logs' / f'england_{args.tag}.log', 'w')


def say(s):
    print(s, flush=True); log.write(s + '\n'); log.flush()


def mech_step(X, dt, theta):
    dW = (np.sqrt(2 * theta * dt / M) * rng.standard_normal(M.size)).reshape(-1, 3) if theta > 0 else 0.0
    C = X + dW; D = M / dt
    def phi(Z):
        e = sh.energy(Z)
        return np.inf if (not np.isfinite(e) or sh.crossings(Z) > 0) else e + 0.5 * (D * ((Z - C).ravel()) ** 2).sum()
    Y = X.copy(); val = phi(Y); r0 = None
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


def advance(X, dt, depth=0):
    Y = mech_step(X, dt, args.theta_m)
    if Y is not None:
        return Y
    if depth >= 12:
        raise RuntimeError('mechanical step failed')
    return advance(advance(X, dt / 2, depth + 1), dt / 2, depth + 1)


X = S.copy(); t = 0.0; apply_states(); sigma = 0.0; nacc = 0; nflip_bias = 0
say(f'england {args.tag}: programmes {args.programmes}, dmu {args.dmu}, theta_s {args.theta_s}, theta_m {args.theta_m}, '
    f'mu_N {args.mu0} -> {args.mu1} over {args.ramp}, nu {args.nu}, dt {args.dt}, seed {args.seed}')
T_, X_, A_, D_, E_, SIG_ = [], [], [], [], [], []; t0 = time.time(); n = 0
while t < args.tmax - 1e-12:
    muN = args.mu0 + (args.mu1 - args.mu0) * min(t / args.ramp, 1.0)
    # internal-state flips at fixed positions
    e1, e2 = X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]
    G_cur = np.stack([(e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)], 1); theta_cur = dihedral(X, H)
    natt = rng.poisson(args.nu * args.dt * nf); changed = False
    for tt in rng.integers(0, nf, natt):
        old = alpha[tt]; choices = [s_ for s_ in range(len(G_states)) if s_ != old]; new = choices[rng.integers(len(choices))]
        dE = face_energy(tt, new, X, G_cur, theta_cur) - face_energy(tt, old, X, G_cur, theta_cur)
        dE -= muN * Aord[tt] * (int(new > 0) - int(old > 0))
        nbr = alpha[NB[tt]]; b = 0.0
        if (nbr == new).sum() >= 2:
            b = args.dmu
        elif (nbr == old).sum() >= 2:
            b = -args.dmu
        if np.log(rng.random()) < -dE / args.theta_s + b:
            alpha[tt] = new; sigma += b; nacc += 1; nflip_bias += (b != 0); changed = True
    if changed:
        apply_states()
    X = advance(X, min(args.dt, args.tmax - t)); t += args.dt; n += 1
    if n % args.save_every == 0 or t >= args.tmax - 1e-12:
        E = sh.energy(X); D = registered_rms(X, Xh, wv) / Req; frac = (alpha > 0).mean()
        T_.append(t); X_.append(X.astype(np.float32)); A_.append(alpha.astype(np.int8)); D_.append(D); E_.append(E); SIG_.append(sigma)
        say(f'  t {t:.2f}: mu_N {muN:.2f}, ordered {frac:.3f}, D/R {D:.4f}, H {E:.4e}, accepted flips {nacc} ({nflip_bias} biased), '
            f'entropy production {sigma:.1f} (work {args.theta_s * sigma:.2e}), crossings {sh.crossings(X)}, {time.time() - t0:.0f}s')
        np.savez_compressed(here / f'england_{args.tag}.npz', t=np.array(T_), X=np.array(X_), alpha=np.array(A_), D=np.array(D_),
                            E=np.array(E_), sigma=np.array(SIG_), args=json.dumps(vars(args)))
say(f'final: t {t:.2f}, ordered {(alpha > 0).mean():.3f}, D/R {D_[-1]:.5f}, entropy production {sigma:.1f}, {time.time() - t0:.0f}s')
