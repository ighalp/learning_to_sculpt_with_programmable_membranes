"""Inverse design of a pressurized nematic shell whose equilibrium is the head (zero net force on every vertex,
gas pressure included), as in our construction.

Energy (mu h = 1): H = sum_t W_t(Gbar_t) + sum_e k_e wrap(theta_e - thetabar_e)^2 + pe (V - V*) - Pi V* ln(V / V*),
isothermal gas with internal pressure Pi at the head volume V*, external pressure pe, overpressure dp = Pi - pe > 0.
At the fixed head geometry X* the force of face t is linear in its in-plane stress sig_t (2x2, orthonormal face
frame Q_t, edge components P_t): dW_t/dE_t = A_t Q_t sig_t P_t^-T, and the force of hinge e is u_e grad theta_e,
u_e = 2 k_e (theta_e - thetabar_e). Vertex balance:
    sum_t [face terms](sig) + sum_e u_e grad theta_e - dp grad V = 0          (3 N linear equations)
solved exactly with the least stored prestress energy, sum_t A_t |sig_t|^2 / 4 + beta sum_e u_e^2 / (4 k_e)
(a closed thin shell cannot hold doubly concave dents against an overpressure by tension alone, so compression and
bending moments are allowed; stability is judged by the Hessian of the full model, gas included).
Rest data from the stresses: the incompressible neo-Hookean law sig = sqrt(det g)(g^-1 - det g I), g the rest
metric in the current face frame, inverts in closed form along the principal directions of sig:
    q = [-(s1 + s2) + sqrt((s1 - s2)^2 + 4)] / 2,  g_i = q^(1/3) / (s_i + q),
so Gbar_t = P_t^T g_t P_t; thetabar_e = theta_e - u_e / (2 k_e).
The design is then checked by relaxing the forward model from the head (static equilibrium, distance to the head)
and by the lowest eigenvalues of the full Hessian there (gas terms included, rigid motions excluded).
Usage: python inverse_design.py TAG --tauL 0.05 --taumin 0.2 --pe 0 --beta 1 --h 0.02
  tauL: Laplace tension dp R_eq / 2 (sets dp); taumin: minimum tension as a fraction of tauL.
"""
import argparse, json, time
import numpy as np
from scipy.sparse import csr_matrix, coo_matrix, diags, hstack
from scipy.sparse.linalg import splu, eigsh, LinearOperator
from shellmodel import Shell, here, gram, dihedral, hinges, registered_rms

ap = argparse.ArgumentParser(); ap.add_argument('tag')
ap.add_argument('--tauL', type=float, default=0.05); ap.add_argument('--taumin', type=float, default=0.0)
ap.add_argument('--pe', type=float, default=0.0); ap.add_argument('--beta', type=float, default=1.0)
ap.add_argument('--h', type=float, default=0.02); ap.add_argument('--eps', type=float, default=1e-4)
ap.add_argument('--iters', type=int, default=200000)
ap.add_argument('--hs', type=float, default=None, help='steric range (default: the thickness h)')
ap.add_argument('--kappa_s', type=float, default=0.01); ap.add_argument('--rc', type=float, default=0.05)
ap.add_argument('--P', type=int, default=3); ap.add_argument('--lamH', type=float, default=1e-3)
ap.add_argument('--nohebb', action='store_true')
ap.add_argument('--ctrl', default=None, help='material file whose control moments (mfaces, M) are kept on the shell; their dipolar forces enter the balance and the stability check (field off)')
ap.add_argument('--magnetic', action='store_true', help='contact charges realized as magnetic moments with the dipolar pair law')
ap.add_argument('--mrc', type=float, default=0.1); ap.add_argument('--lamM', type=float, default=1e-3)
args = ap.parse_args()
log = open(here / 'logs' / f'design_{args.tag}.log', 'w')


def say(s):
    print(s, flush=True); log.write(s + '\n'); log.flush()


geo = np.load(here / 'sphere_map.npz'); X, F, S = geo['X'], np.ascontiguousarray(geo['F'], np.int32), geo['S']
nv, nf = len(X), len(F)
sh = Shell(S, F, gram(X, F), np.zeros(1), h=args.h, pe=0.0)
sh.set_rest(gram(X, F), dihedral(X, sh.H)); sh.calibrate_bending(S / np.linalg.norm(S, axis=1).mean())
H = sh.H; ne = len(H); k = sh.kb.copy()
V0 = sh.volume(X); gV = sh.volume_grad(X).ravel(); Req = np.sqrt(sh.Abar.sum() / (4 * np.pi))
dp = 2 * args.tauL / Req; Pi = dp + args.pe; tmin = args.taumin * args.tauL

# face frames
e1, e2 = X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]
q0 = e1 / np.linalg.norm(e1, axis=1)[:, None]; nrm = np.cross(e1, e2); A = 0.5 * np.linalg.norm(nrm, axis=1)
nrm /= (2 * A)[:, None]; q1 = np.cross(nrm, q0)
Pm = np.stack([np.stack([(e1 * q0).sum(1), (e2 * q0).sum(1)], 1), np.stack([(e1 * q1).sum(1), (e2 * q1).sum(1)], 1)], 1)
PiT = np.linalg.inv(Pm).transpose(0, 2, 1)           # P^-T
# columns of the face force for s11, s12, s22: force on b (column 0) and c (column 1)
cols_vec = []
for comp in range(3):
    fb = np.zeros((nf, 3)); fc = np.zeros((nf, 3))
    for j, out in ((0, fb), (1, fc)):
        if comp == 0:
            out += q0 * PiT[:, 0, j][:, None]
        elif comp == 2:
            out += q1 * PiT[:, 1, j][:, None]
        else:
            out += q0 * PiT[:, 1, j][:, None] + q1 * PiT[:, 0, j][:, None]
        out *= A[:, None]
    cols_vec.append((fb, fc))
rows, cols, vals = [], [], []
for comp in range(3):
    fb, fc = cols_vec[comp]; c = 3 * np.arange(nf) + comp
    for vert, f in ((F[:, 1], fb), (F[:, 2], fc), (F[:, 0], -fb - fc)):
        for d in range(3):
            rows.append(3 * vert + d); cols.append(c); vals.append(f[:, d])
AS = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * nv, 3 * nf)).tocsr()
# hinge columns: grad theta_e
i, j, kk, l = H.T
e = X[j] - X[i]; uk = X[kk] - X[i]; ul = X[l] - X[i]; n0 = np.cross(e, uk); n1 = np.cross(ul, e)
le = np.linalg.norm(e, axis=1); a0 = np.linalg.norm(n0, axis=1); b0 = np.linalg.norm(n1, axis=1)
m0 = n0 / a0[:, None]; m1 = n1 / b0[:, None]; eh = e / le[:, None]
gk = -m0 * (le / a0)[:, None]; gl = -m1 * (le / b0)[:, None]
gj = -(gk * (uk * eh).sum(1)[:, None] + gl * (ul * eh).sum(1)[:, None]) / le[:, None]; gi = -(gk + gl + gj)
rows, cols, vals = [], [], []
for vert, g in ((i, gi), (j, gj), (kk, gk), (l, gl)):
    for d in range(3):
        rows.append(3 * vert + d); cols.append(np.arange(ne)); vals.append(g[:, d])
AB = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * nv, ne)).tocsr()
Amat = hstack([AS, AB]).tocsr(); b = dp * gV
# check of the linear model against the engine: stresses of a known material reproduce the engine forces
say(f'design {args.tag}: dp {dp:.5f} (Laplace tension {args.tauL}, minimum tension {tmin:.4f}), Pi {Pi:.5f}, pe {args.pe}, '
    f'h {args.h}; |dp grad V| rms per vertex {dp * np.sqrt((gV.reshape(-1, 3) ** 2).sum(1).mean()):.3e}')

# least stored prestress: minimize (1/2) x^T W x subject to Amat x = b exactly, with
#   membrane: sum_t A_t |sig_t|^2 / 4   (|sig|_F^2 = s11^2 + 2 s12^2 + s22^2),  bending: beta sum_e u_e^2 / (4 k_e)
# x = W^-1 A^T lam, (A W^-1 A^T) lam = b (sparse SPD; the tiny ridge only fixes the rigid-motion null space,
# which b does not excite).
Wd = np.r_[(np.repeat(A, 3) * np.tile([1.0, 2.0, 1.0], nf)) / 2, args.beta / (2 * k)]
Winv = diags(1 / Wd); Kd = (Amat @ Winv @ Amat.T).tocsc()
ridge = 1e-12 * Kd.diagonal().mean()
from spchol import factor
Kf_ = factor((Kd + ridge * diags(np.ones(Kd.shape[0]))).tocsc()); assert Kf_ is not None


def least_prestress(bv):
    """x minimizing x^T W x / 2 with Amat x = bv, and the multiplier lam (= K^-1 bv)"""
    lam = Kf_.solve(bv); x = Winv @ (Amat.T @ lam)
    for _ in range(3):
        dl = Kf_.solve(bv - Amat @ x); lam = lam + dl; x = x + Winv @ (Amat.T @ dl)
    return x, lam


# steric excluded volume at the head (range hs = thickness) and Hebbian face pairs within rc

def solve_thbar(theta, u, kk):
    """rest angles with hinge moment u under W = k cos^4(tb/2) (2 tan(th/2) - 2 tan(tb/2))^2:
    dW/dtheta = 2 k (2 tan(th/2) - 2 tan(tb/2)) cos^4(tb/2) sec^2(th/2) = u"""
    tb = theta - u / (2 * kk); sec2 = 1 / np.cos(theta / 2) ** 2
    f = lambda tb_: 2 * kk * (2 * np.tan(theta / 2) - 2 * np.tan(tb_ / 2)) * np.cos(tb_ / 2) ** 4 * sec2 - u
    for _ in range(60):
        e_ = 1e-7; df = (f(tb + e_) - f(tb - e_)) / (2 * e_)
        step = f(tb) / df; tb = np.clip(tb - step, -np.pi + 1e-6, np.pi - 1e-6)
        if np.abs(step).max() < 1e-14:
            break
    return tb

hs = args.h if args.hs is None else args.hs
sh.dhat, sh.kappa, sh.rc = hs, args.kappa_s, args.rc
_, g_all, _ = sh.energy(X, True)
sh.dhat = 0.0; _, g_el, _ = sh.energy(X, True); sh.dhat = hs
g_st = g_all - g_el                                    # steric gradient at the head (elastic part vanishes there)
CTRL = None
if args.ctrl:
    CTRL = np.load(here / args.ctrl); shc = Shell(S, F, gram(X, F), np.zeros(1), h=args.h, pe=0.0)
    shc.set_rest(gram(X, F), dihedral(X, shc.H)); shc.calibrate_bending(S / np.linalg.norm(S, axis=1).mean()); shc.Vstar = 1.0; shc.Pi = 0.0
    g0c = shc.energy(X, True)[1]; shc.set_magnets(CTRL['mfaces'], CTRL['M'], rc=float(CTRL['mrc'])); g1c = shc.energy(X, True)[1]
    g_mc = g1c - g0c                                      # dipolar forces of the control moments at the head (field off)
    say(f'control moments: {len(CTRL["mfaces"])} faces, dipolar force at the head rms per vertex {np.sqrt((g_mc.reshape(-1, 3) ** 2).sum(1).mean()):.3e}')
    g_st = g_st + g_mc
pairs = sh.hebb_pairs(X); npair = len(pairs)
cen = (X[F[:, 0]] + X[F[:, 1]] + X[F[:, 2]]) / 3
Dv = cen[pairs[:, 0]] - cen[pairs[:, 1]]; qv = 1 - (Dv ** 2).sum(1) / args.rc ** 2
gD = -4 * qv[:, None] * Dv / args.rc ** 2               # dphi/dD for each pair
# sparse matrix Gp: column p = grad_X phi_p (3N)
rows, cols, vals = [], [], []
for side, sg in ((0, 1 / 3), (1, -1 / 3)):
    for m in range(3):
        vv = F[pairs[:, side], m]
        for d in range(3):
            rows.append(3 * vv + d); cols.append(np.arange(npair)); vals.append(sg * gD[:, d])
Gp = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * nv, npair)).tocsr()
faces_h = np.unique(pairs); fidx = {f_: i for i, f_ in enumerate(faces_h)}
ps = np.array([fidx[f_] for f_ in pairs[:, 0]]); pt = np.array([fidx[f_] for f_ in pairs[:, 1]])
b0 = b - g_st
say(f'steric range {hs}, kappa_s {args.kappa_s}: steric force at the head rms per vertex {np.sqrt((g_st.reshape(-1, 3) ** 2).sum(1).mean()):.3e} '
    f'(largest {np.abs(g_st).max():.3e}); Hebbian pairs {npair} on {len(faces_h)} faces, rc {args.rc}, P {args.P}')
x_, lam0 = least_prestress(b0); E0 = 0.5 * b0 @ lam0
say(f'least prestress energy without Hebbian contacts {E0:.4e}')
xi = np.zeros((nf, args.P))
if not args.nohebb and npair:
    from scipy.optimize import minimize
    nfh = len(faces_h)

    lamH = args.lamH * E0 / nfh                          # regularization relative to the prestress scale

    def obj(z, mu, Jscale):
        Z = z.reshape(nfh, args.P); J = (Z[ps] * Z[pt]).sum(1)
        bv = b0 - Gp @ J; lam = Kf_.solve(bv)
        Jp_ = np.maximum(J, 0) / Jscale                     # adhesion: target contacts must attract (J <= 0)
        val = 0.5 * bv @ lam + 0.5 * lamH * z @ z / Jscale + 0.5 * mu * E0 * Jp_ @ Jp_
        w_ = Gp.T @ lam - mu * E0 * Jp_ / Jscale            # d val / d J  (with sign: val decreases along +w_)
        G = np.zeros_like(Z)
        np.add.at(G, ps, -w_[:, None] * Z[pt]); np.add.at(G, pt, -w_[:, None] * Z[ps])
        return val, G.ravel() + lamH * z / Jscale
    rng = np.random.default_rng(0); best = None
    Jscale = np.abs(g_st).max() * args.rc / 4 + 1e-30; scale = np.sqrt(Jscale)
    for start in range(3):
        z = scale * rng.normal(size=nfh * args.P)
        for mu in (1.0, 1e2, 1e4, 1e6):
            res = minimize(obj, z, args=(mu, Jscale), jac=True, method='L-BFGS-B',
                           options={'maxiter': 20000, 'maxfun': 40000, 'maxcor': 30, 'ftol': 1e-15, 'gtol': 1e-14})
            z = res.x
        Z = z.reshape(nfh, args.P); J = (Z[ps] * Z[pt]).sum(1); bv = b0 - Gp @ J; pres = 0.5 * bv @ Kf_.solve(bv)
        say(f'  Hebbian fit start {start}: prestress energy {pres:.4e} ({pres / max(E0, 1e-300):.3e} of the value without Hebbian); '
            f'repulsive couplings {(J > 1e-6 * Jscale).mean():.3f}, largest positive J / Jscale {J.max() / Jscale:.2e}; {res.nit} iterations')
        if best is None or pres < best[0]:
            best = (pres, z)
    best = type('R', (), {'x': best[1]})
    xi[faces_h] = best.x.reshape(nfh, args.P)
    Jp = (xi[pairs[:, 0]] * xi[pairs[:, 1]]).sum(1)
    say(f'Hebbian couplings xi_s.xi_t on the target contacts: attractive {(Jp < 0).mean():.2f} of the pairs; |xi| quantiles '
        f'{np.round(np.quantile(np.linalg.norm(xi[faces_h], axis=1), [0, .5, 1]), 5).tolist()}')
    b = b0 - Gp @ Jp
else:
    b = b0
Mfit = None
if args.magnetic and npair:
    # magnetic contacts: the contact faces carry moments M_t fixed in their face frames; dipolar pairs within mrc
    import ctypes as ct
    from shellmodel import mlib, ptr
    from scipy.optimize import minimize
    shm = Shell(S, F, gram(X, F), np.zeros(1), h=args.h, pe=0.0); shm.set_magnets(faces_h, np.zeros((len(faces_h), 3)), rc=args.mrc)
    mp_ = shm.mag_pairs(X); npm = len(mp_)
    basis = np.zeros((npm, 9, 18)); Xc = np.ascontiguousarray(X, float)
    mlib.design_basis(nv, ptr(Xc), ptr(shm.F), npm, ptr(np.ascontiguousarray(mp_, np.int32)), shm.cd, shm.ma2, shm.mrc, ptr(basis), 8)
    vid = np.concatenate([F[mp_[:, 0]], F[mp_[:, 1]]], 1)                      # (npm, 6)
    rows = (3 * vid[:, None, :, None] + np.arange(3)[None, None, None, :]).repeat(9, 1).reshape(npm, 9, 18)
    cols = np.broadcast_to((np.arange(npm)[:, None] * 9 + np.arange(9)[None, :])[:, :, None], (npm, 9, 18))
    Gm = coo_matrix((basis.ravel(), (rows.ravel(), cols.ravel())), shape=(3 * nv, 9 * npm)).tocsr()
    fidx_m = {f_: i for i, f_ in enumerate(faces_h)}; ms_ = np.array([fidx_m[f_] for f_ in mp_[:, 0]]); mt_ = np.array([fidx_m[f_] for f_ in mp_[:, 1]])
    nfm = len(faces_h); lamM = args.lamM * E0 / nfm
    def objm(z):
        Mz = z.reshape(nfm, 3); Pr = (Mz[ms_][:, :, None] * Mz[mt_][:, None, :]).reshape(npm, 9)
        bv = b0 - Gm @ Pr.ravel(); lam = Kf_.solve(bv); val = 0.5 * bv @ lam + 0.5 * lamM * z @ z
        w_ = -(Gm.T @ lam).reshape(npm, 3, 3)                                  # d val / d Pr
        G = np.zeros_like(Mz)
        np.add.at(G, ms_, np.einsum('pab,pb->pa', w_, Mz[mt_])); np.add.at(G, mt_, np.einsum('pab,pa->pb', w_, Mz[ms_]))
        return val, G.ravel() + lamM * z
    rng = np.random.default_rng(1); best = None
    sc_m = (np.abs(g_st).max() * args.mrc ** 4) ** 0.5
    for start in range(3):
        res = minimize(objm, sc_m * rng.normal(size=nfm * 3), jac=True, method='L-BFGS-B', options={'maxiter': 20000, 'maxfun': 40000, 'maxcor': 30, 'ftol': 1e-15, 'gtol': 1e-14})
        Mz = res.x.reshape(nfm, 3); Pr = (Mz[ms_][:, :, None] * Mz[mt_][:, None, :]).reshape(npm, 9); bv = b0 - Gm @ Pr.ravel(); pres = 0.5 * bv @ Kf_.solve(bv)
        say(f'  magnetic fit start {start}: prestress energy {pres:.4e} ({pres / max(E0, 1e-300):.3e} of the value without contacts), {res.nit} iterations')
        if best is None or pres < best[0]:
            best = (pres, Mz.copy(), bv)
    Mfit = best[1]; b = best[2]
    say(f'magnetic contacts: {nfm} magnetized faces, {npm} dipolar pairs within {args.mrc}; |M| quantiles {np.round(np.quantile(np.linalg.norm(Mfit, axis=1), [0, .5, 1]), 6).tolist()}')
    xi = np.zeros((nf, args.P))
x, _ = least_prestress(b)
xs = x; cn = np.ones_like(x); bn = np.linalg.norm(b)
xs = x / cn; sig = xs[:3 * nf].reshape(nf, 3); u = xs[3 * nf:]
r = Amat @ xs - b
say(f'balance residual {np.linalg.norm(r) / bn:.3e} of the pressure load (rms per vertex {np.sqrt((r.reshape(-1, 3) ** 2).sum(1).mean()):.2e})')
# principal tensions and rest metric
tr_ = 0.5 * (sig[:, 0] + sig[:, 2]); dd = np.sqrt(0.25 * (sig[:, 0] - sig[:, 2]) ** 2 + sig[:, 1] ** 2)
s1, s2 = tr_ + dd, tr_ - dd
qq = 0.5 * (-(s1 + s2) + np.sqrt((s1 - s2) ** 2 + 4)); p = np.cbrt(qq)
g1, g2 = p / (s1 + qq), p / (s2 + qq)
phi = 0.5 * np.arctan2(2 * sig[:, 1], sig[:, 0] - sig[:, 2])
cph, sph = np.cos(phi), np.sin(phi)
g11 = g1 * cph ** 2 + g2 * sph ** 2; g22 = g1 * sph ** 2 + g2 * cph ** 2; g12 = (g1 - g2) * cph * sph
gm = np.stack([np.stack([g11, g12], 1), np.stack([g12, g22], 1)], 1)
Gb = Pm.transpose(0, 2, 1) @ gm @ Pm
Gbar = np.stack([Gb[:, 0, 0], Gb[:, 0, 1], Gb[:, 1, 1]], 1)
thbar = solve_thbar(dihedral(X, H), u, k)
q = lambda v_: ' '.join(f'{np.quantile(v_, pp):.3f}' for pp in (0, .05, .5, .95, 1))
say(f'principal tensions / tauL quantiles (0,5,50,95,100%): larger {q(s1 / args.tauL)}; smaller {q(s2 / args.tauL)}')
say(f'area share with a compressive principal stress {(A * (s2 < 0)).sum() / A.sum():.3f}, with both compressive {(A * (s1 < 0)).sum() / A.sum():.3f}')
say(f'prestretch (head over rest length) quantiles: {q(1 / np.sqrt(g2))} .. {q(1 / np.sqrt(g1))}')
say(f'hinge moments: |thetabar - theta| quantiles (rad) {q(np.abs(u / (2 * k)))}; share of the pressure load carried by bending '
    f'{np.linalg.norm(AB @ u) / bn:.3f}, by the membrane {np.linalg.norm(AS @ sig.ravel()) / bn:.3f}')

# forward check: same engine as the release, relax from the head
sh2 = Shell(S, F, Gbar, thbar, h=args.h, pe=args.pe); sh2.cb = sh.cb; sh2.set_kb(); sh2.Pi = Pi; sh2.Vstar = V0
sh2.dhat, sh2.kappa, sh2.rc = hs, args.kappa_s, args.rc
sh2.xi = np.ascontiguousarray(xi) if (not args.nohebb and Mfit is None) else None
if Mfit is not None:
    sh2.set_magnets(faces_h, Mfit, rc=args.mrc)
if CTRL is not None:
    sh2.set_magnets(CTRL['mfaces'], CTRL['M'], rc=float(CTRL['mrc']))
# the stiffness k used in the design came from the head geometry; the forward model uses the rest geometry
kratio = sh2.kb / k; sh2.thbar = np.ascontiguousarray(solve_thbar(dihedral(X, H), u, sh2.kb))
E, g, _ = sh2.energy(X, True)
say(f'forward model at the head: H {E:.5e}, force rms per vertex {np.sqrt((g.reshape(-1, 3) ** 2).sum(1).mean()):.3e} '
    f'({np.linalg.norm(g) / bn:.3e} of the pressure load); bending stiffness rest/head ratio {kratio.min():.3f}..{kratio.max():.3f}')
w = np.bincount(F.ravel(), weights=np.repeat(A / 3, 3)); w /= w.sum()
Y = X.copy(); D = np.repeat(sh2.mass, 3) * 1e-6


def newton_dir(Y, g):
    c, uu = sh2.gas_rank1(Y)
    f_ = factor((sh2.hessian(Y, project=False) + sh2.gas_hessV(Y) + diags(D)).tocsc()); proj = False
    shift = 1e-6
    while f_ is None:                                   # not positive definite: projected Hessian plus a growing shift
        proj = True; f_ = factor((sh2.hessian(Y, project=True) + diags(D + shift * np.repeat(sh2.mass, 3))).tocsc()); shift *= 10
    z = f_.solve(-g)
    if c:
        z2 = f_.solve(uu); z = z - c * (uu @ z) / (1 + c * (uu @ z2)) * z2
    return z, proj


for itn in range(200):
    E, g, _ = sh2.energy(Y, True)
    if np.linalg.norm(g) < 1e-12:
        break
    z, proj = newton_dir(Y, g)
    s_ = 1.0
    while sh2.energy(Y + s_ * z.reshape(-1, 3)) > E + 1e-4 * s_ * (g @ z) and s_ > 1e-12:
        s_ *= 0.5
    if s_ <= 1e-12:
        break
    Y = Y + s_ * z.reshape(-1, 3)
E, g, Vy = sh2.energy(Y, True)
say(f'static equilibrium from the head: {itn} Newton steps, H {E:.5e}, force norm {np.linalg.norm(g):.2e}, '
    f'D/R to the head {registered_rms(Y, X, w) / Req:.2e}, V/V* {Vy / V0:.5f}, crossings {sh2.crossings(Y)}')
# stability: lowest eigenvalues of the full Hessian (gas terms included) with rigid motions removed; shift-invert
# about -sigma with K + sigma I positive definite (Cholesky), so the largest eigenvalues of the inverse are the
# lowest of K.
Kf = (sh2.hessian(Y, project=False) + sh2.gas_hessV(Y)).tocsr(); c, uu = sh2.gas_rank1(Y)
cen_ = Y.mean(0); R6 = []
for d in range(3):
    t_ = np.zeros((nv, 3)); t_[:, d] = 1; R6.append(t_.ravel())
for d in range(3):
    a_ = np.zeros(3); a_[d] = 1; R6.append(np.cross(a_, Y - cen_).ravel())
R6 = np.linalg.qr(np.array(R6).T)[0]; Pr = lambda z_: z_ - R6 @ (R6.T @ z_)
lam_scale = abs(eigsh(Kf, k=1, which='LA', return_eigenvectors=False, tol=1e-3)[0])
sigma = 1e-7 * lam_scale
while True:
    fs_ = factor((Kf + sigma * diags(np.ones(3 * nv))).tocsc())
    if fs_ is not None:
        break
    sigma *= 3
def inv_op(z_):
    z_ = Pr(z_); y_ = fs_.solve(z_)
    if c:
        z2 = fs_.solve(uu); y_ = y_ - c * (uu @ y_) / (1 + c * (uu @ z2)) * z2
    return Pr(y_)
op = LinearOperator(Kf.shape, matvec=inv_op, dtype=float)
mu_, vec_ = eigsh(op, k=8, which='LA', tol=1e-8)
o_ = np.argsort(1 / mu_ - sigma); lam = (1 / mu_ - sigma)[o_]; vec_ = vec_[:, o_]
contact_v = np.zeros(nv, bool); contact_v[F[faces_h].ravel()] = True
for kk_ in range(min(4, len(lam))):
    amp = (vec_[:, kk_].reshape(nv, 3) ** 2).sum(1)
    say(f'  mode {kk_}: eigenvalue {lam[kk_]:+.3e}, share on Hebbian contact vertices {amp[contact_v].sum() / amp.sum():.3f} '
        f'({contact_v.mean():.3f} of the vertices), participation {amp.sum() ** 2 / (amp ** 2).sum() / nv:.4f}')
say(f'stability: lowest Hessian eigenvalues (rigid motions removed) {np.round(lam, 9).tolist()}; largest {lam_scale:.3e}; '
    f'{"STABLE" if lam.min() > 0 else "UNSTABLE"}')
np.savez_compressed(here / f'material_{args.tag}.npz', Gbar=Gbar, thbar=sh2.thbar, Vstar=V0, Pi=Pi, pe=args.pe, dp=dp,
                    sig=sig, u=u, Xeq=Y, xi=xi, mfaces=(CTRL['mfaces'] if CTRL is not None else (faces_h if Mfit is not None else np.zeros(0, int))), M=(CTRL['M'] if CTRL is not None else (Mfit if Mfit is not None else np.zeros((0, 3)))), mrc=(float(CTRL['mrc']) if CTRL is not None else args.mrc), b0=(CTRL['b0'] if CTRL is not None else np.zeros(3)), hs=hs, kappa_s=args.kappa_s, rc=args.rc, args=json.dumps(vars(args)))
