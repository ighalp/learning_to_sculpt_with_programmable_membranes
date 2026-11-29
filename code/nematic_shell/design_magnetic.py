"""Joint inverse design of the programmed membrane and its magnetization (control by a uniform field).

Unknowns: the elastic programme (rest metric and rest angles of every triangle and hinge, through the stresses sigma_t
and hinge moments u_e of the least-prestress solve) and the magnetic moments M_t of all faces (components in the
face frames). Requirements:
  (i)  with the external field off, every vertex force of the head vanishes: membrane, bending, gas (balanced at V*),
       steric (range capped by the target gaps, so zero at the head) and the dipolar forces of the moments;
  (ii) with the uniform field B (direction b, magnitude Bmag) switched on at the sphere, the field forces push the
       shell toward the head: -grad H_Z(S; M) close to f* = gamma M_drag (X* - S), rms |f*| = FC;
  (iii) the head is a stable equilibrium with the field off (checked by the Hessian; lam is raised until it is).
For given moments the stresses follow from the least-prestress solve as in inverse_design.py; the moments minimize
    J(M) = P(M) / P0 + wc |F_Z(M) - f*|^2 / |f*|^2 + lam |M|^2 / |M0|^2,
P(M) the prestress energy needed to balance the dipolar forces at the head, P0, M0 the values for the imprinted start
(moments along b in the target frames). The field knows nothing about the head; all target information is in
(M, programme). Usage: python design_magnetic.py TAG --b 0,0,1 --Bmag 300 --mu 0.01 --wc 1 --lam 0.1 --FC 0.03
"""
import os, argparse, json, time
import numpy as np
from scipy.sparse import coo_matrix, diags, hstack
from scipy.sparse.linalg import eigsh, LinearOperator
from scipy.optimize import minimize
from shellmodel import Shell, here, gram, dihedral, registered_rms, mlib, ptr
from spchol import factor

ap = argparse.ArgumentParser(); ap.add_argument('tag')
ap.add_argument('--b', default='0,0,1'); ap.add_argument('--Bmag', type=float, default=300.0)
ap.add_argument('--mu', type=float, default=0.01); ap.add_argument('--wc', type=float, default=1.0)
ap.add_argument('--lam', type=float, default=0.1); ap.add_argument('--FC', type=float, default=0.03)
ap.add_argument('--wh', type=float, default=0.0, help='weight of the field force at the head (keeps the head in place under the field)')
ap.add_argument('--mcap', type=float, default=None, help='cap of |M_t|/A_t (code units; Eq. units: B_r sqrt(h/(4 pi mu0 mu)))')
ap.add_argument('--wcap', type=float, default=100.0)
ap.add_argument('--tilt', default=None, help='npz with events: X (nb,nv,3) states, v (nb,3nv) deciding modes oriented toward the head, '
                'bdir (nb,3) pulse directions, Bmag (nb) pulse amplitudes; replaces the push toward the head by mode tilts')
ap.add_argument('--tau', type=float, default=1e-4, help='required projected field force v.F_Z on each deciding mode')
ap.add_argument('--wt', type=float, default=1.0)
ap.add_argument('--pe', type=float, default=0.1); ap.add_argument('--h', type=float, default=0.02)
ap.add_argument('--kappa_s', type=float, default=1e-3); ap.add_argument('--mrc', type=float, default=0.1)
ap.add_argument('--target', default='A', choices=['A', 'B'])
args = ap.parse_args()
log = open(here / 'logs' / f'design_{args.tag}.log', 'w')


def say(s):
    print(s, flush=True); log.write(s + '\n'); log.flush()


geo = np.load(here / os.environ.get('SCULPT_GEO', 'sphere_map.npz')); S, F = geo['S'], np.ascontiguousarray(geo['F'], np.int32)
X = geo['X'] if args.target == 'A' else np.load(here.parent / 'second_head' / 'head_b_target.npz')['X']
nv, nf = len(X), len(F)
sh = Shell(S, F, gram(X, F), np.zeros(1), h=args.h, pe=0.0)
sh.set_rest(gram(X, F), dihedral(X, sh.H)); sh.calibrate_bending(S / np.linalg.norm(S, axis=1).mean())
H = sh.H; ne = len(H); k = sh.kb.copy(); V0 = sh.volume(X); A_ = sh.Abar.copy()
Req = np.sqrt(A_.sum() / (4 * np.pi)); M_drag = np.repeat(sh.mass, 3)
# ---- linear balance operator (as in inverse_design.py): face stresses and hinge moments -> vertex forces
e1, e2 = X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]
q0 = e1 / np.linalg.norm(e1, axis=1)[:, None]; nrm = np.cross(e1, e2); A = 0.5 * np.linalg.norm(nrm, axis=1)
nrm /= (2 * A)[:, None]; q1 = np.cross(nrm, q0)
Pm = np.stack([np.stack([(e1 * q0).sum(1), (e2 * q0).sum(1)], 1), np.stack([(e1 * q1).sum(1), (e2 * q1).sum(1)], 1)], 1)
PiT = np.linalg.inv(Pm).transpose(0, 2, 1)
rows, cols, vals = [], [], []
for comp in range(3):
    for j, vert in ((0, F[:, 1]), (1, F[:, 2])):
        if comp == 0: f_ = q0 * PiT[:, 0, j][:, None]
        elif comp == 2: f_ = q1 * PiT[:, 1, j][:, None]
        else: f_ = q0 * PiT[:, 1, j][:, None] + q1 * PiT[:, 0, j][:, None]
        f_ = f_ * A[:, None]
        for d in range(3):
            rows += [3 * vert + d, 3 * F[:, 0] + d]; cols += [3 * np.arange(nf) + comp] * 2; vals += [f_[:, d], -f_[:, d]]
AS = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * nv, 3 * nf)).tocsr()
i, j, kk, l = H.T
e = X[j] - X[i]; uk = X[kk] - X[i]; ul = X[l] - X[i]; n0 = np.cross(e, uk); n1 = np.cross(ul, e)
le = np.linalg.norm(e, axis=1); a0 = np.linalg.norm(n0, axis=1); b0n = np.linalg.norm(n1, axis=1)
m0 = n0 / a0[:, None]; m1 = n1 / b0n[:, None]; eh = e / le[:, None]
gk = -m0 * (le / a0)[:, None]; gl = -m1 * (le / b0n)[:, None]
gj = -(gk * (uk * eh).sum(1)[:, None] + gl * (ul * eh).sum(1)[:, None]) / le[:, None]; gi = -(gk + gl + gj)
rows, cols, vals = [], [], []
for vert, g in ((i, gi), (j, gj), (kk, gk), (l, gl)):
    for d in range(3):
        rows.append(3 * vert + d); cols.append(np.arange(ne)); vals.append(g[:, d])
AB = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * nv, ne)).tocsr()
Amat = hstack([AS, AB]).tocsr()
Wd = np.r_[(np.repeat(A, 3) * np.tile([1.0, 2.0, 1.0], nf)) / 2, 1.0 / (2 * k)]
Winv = diags(1 / Wd); Kd = (Amat @ Winv @ Amat.T).tocsc(); ridge = 1e-12 * Kd.diagonal().mean()
Kf_ = factor((Kd + ridge * diags(np.ones(Kd.shape[0]))).tocsc()); assert Kf_ is not None


def least_prestress(bv):
    lam = Kf_.solve(bv); x = Winv @ (Amat.T @ lam)
    for _ in range(3):
        dl = Kf_.solve(bv - Amat @ x); lam = lam + dl; x = x + Winv @ (Amat.T @ dl)
    return x, lam


# ---- dipolar basis at the head (all faces magnetized, field off)
shm = Shell(S, F, gram(X, F), np.zeros(1), h=args.h, pe=0.0); allf = np.arange(nf)
shm.set_magnets(allf, np.zeros((nf, 3)), rc=args.mrc)
mp_ = shm.mag_pairs(X); npm = len(mp_)
basis = np.zeros((npm, 9, 18)); Xc = np.ascontiguousarray(X, float)
mlib.design_basis(nv, ptr(Xc), ptr(F), npm, ptr(np.ascontiguousarray(mp_, np.int32)), shm.cd, shm.ma2, shm.mrc, ptr(basis), 8)
vid = np.concatenate([F[mp_[:, 0]], F[mp_[:, 1]]], 1)
rw = (3 * vid[:, None, :, None] + np.arange(3)[None, None, None, :]).repeat(9, 1).reshape(npm, 9, 18)
cl = np.broadcast_to((np.arange(npm)[:, None] * 9 + np.arange(9)[None, :])[:, :, None], (npm, 9, 18))
Gm = coo_matrix((basis.ravel(), (rw.ravel(), cl.ravel())), shape=(3 * nv, 9 * npm)).tocsr()
ms_, mt_ = mp_[:, 0], mp_[:, 1]
# ---- Zeeman force basis at the sphere: force = -Z M (M stacked per face, 3 components)
bdir = np.array([float(v) for v in args.b.split(',')]); bdir /= np.linalg.norm(bdir); Bvec = np.ascontiguousarray(args.Bmag * bdir)
zb = np.zeros((nf, 3, 9)); Sc = np.ascontiguousarray(S, float)
mlib.zeeman_basis(nv, ptr(Sc), ptr(F), nf, ptr(allf.astype(np.int32)), ptr(Bvec), ptr(zb), 8)
zr = (3 * F[:, None, :, None] + np.arange(3)[None, None, None, :]).reshape(nf, 1, 9).repeat(3, 1)
zc = np.broadcast_to((3 * np.arange(nf)[:, None] + np.arange(3)[None, :])[:, :, None], (nf, 3, 9))
Z = coo_matrix((zb.ravel(), (zr.ravel(), zc.ravel())), shape=(3 * nv, 3 * nf)).tocsr()
zbh = np.zeros((nf, 3, 9)); Xc2 = np.ascontiguousarray(X, float)
mlib.zeeman_basis(nv, ptr(Xc2), ptr(F), nf, ptr(allf.astype(np.int32)), ptr(Bvec), ptr(zbh), 8)
Zh = coo_matrix((zbh.ravel(), (zr.ravel(), zc.ravel())), shape=(3 * nv, 3 * nf)).tocsr()   # field force basis at the head
TB = []
if args.tilt:
    tz = np.load(here / args.tilt)
    for b_ in range(len(tz['v'])):
        Bb = np.ascontiguousarray(float(tz['Bmag'][b_]) * tz['bdir'][b_] / np.linalg.norm(tz['bdir'][b_]))
        zt = np.zeros((nf, 3, 9)); Xb = np.ascontiguousarray(tz['X'][b_], float)
        mlib.zeeman_basis(nv, ptr(Xb), ptr(F), nf, ptr(allf.astype(np.int32)), ptr(Bb), ptr(zt), 8)
        Zb = coo_matrix((zt.ravel(), (zr.ravel(), zc.ravel())), shape=(3 * nv, 3 * nf)).tocsr()
        vb = tz['v'][b_]; TB.append(-(Zb.T @ vb))   # unit mode / (safety |f0|): tau = 1 means psi.F_Z = safety |f0|
    TB = np.array(TB)
fstar = (M_drag * (X - S).ravel()); fstar *= args.FC / np.sqrt((fstar.reshape(-1, 3) ** 2).sum(1).mean())
# ---- imprinted start: moments along b in the target frames
u_ = q0; v_ = q1; n_ = nrm
M0 = args.mu * A_[:, None] * np.stack([u_ @ bdir, v_ @ bdir, n_ @ bdir], 1)


def parts(z):
    Mz = z.reshape(nf, 3); Pr = (Mz[ms_][:, :, None] * Mz[mt_][:, None, :]).reshape(npm, 9)
    bv = -(Gm @ Pr.ravel()); lam = Kf_.solve(bv); P = 0.5 * bv @ lam
    fz = -(Z @ z); C = 0.5 * ((fz - fstar) ** 2).sum()
    return Mz, Pr, bv, lam, P, fz, C


_, _, _, _, P0, fz0, C0 = parts(M0.ravel()); N0 = (M0 ** 2).sum(); Cs = 0.5 * (fstar ** 2).sum()
P0 = max(P0, 1e-30)                                      # no dipolar pairs at the head (head B): prestress term vanishes
say(f'design {args.tag}: geometry {os.environ.get("SCULPT_GEO", "sphere_map.npz")} (target flag {args.target}), field direction {bdir}, |B| {args.Bmag}, {npm} dipolar pairs at the head (field off); '
    f'imprinted start: prestress {P0:.3e}, control misfit {C0 / Cs:.3f} of |f*|^2, field force rms {np.sqrt((fz0.reshape(-1, 3) ** 2).sum(1).mean()):.3e}')


def J(z, lamr):
    Mz, Pr, bv, lam, P, fz, C = parts(z)
    val = P / P0 + args.wc * C / Cs + lamr * (z @ z) / N0
    fh = Zh @ z; val += args.wh * 0.5 * (fh @ fh) / Cs
    if len(TB):
        pt = TB @ z; sh_ = np.maximum(args.tau - pt, 0) / args.tau; val += args.wt * (sh_ ** 2).sum()
        gt = -2 * args.wt * (sh_ / args.tau) @ TB
    if args.mcap:
        nm = np.linalg.norm(Mz, axis=1) / A_; ex = np.maximum(nm - args.mcap, 0) / args.mcap
        val += args.wcap * (ex ** 2).sum() / nf
        gcap = (2 * args.wcap / nf) * (ex / args.mcap / A_ / np.maximum(nm * A_, 1e-300))[:, None] * Mz
    w_ = (Gm.T @ lam).reshape(npm, 3, 3)                    # dP/dPr = -(Gm^T lam)
    G = np.zeros_like(Mz)
    np.add.at(G, ms_, -np.einsum('pab,pb->pa', w_, Mz[mt_])); np.add.at(G, mt_, -np.einsum('pab,pa->pb', w_, Mz[ms_]))
    grad = G.ravel() / P0 + args.wc * (-(Z.T @ (fz - fstar))) / Cs + 2 * lamr * z / N0 + args.wh * (Zh.T @ fh) / Cs
    if args.mcap:
        grad = grad + gcap.ravel()
    if len(TB):
        grad = grad + gt
    return val, grad


def build_and_check(Mz, label):
    """least-prestress programme for these moments, forward check and stability with the field off"""
    Pr = (Mz[ms_][:, :, None] * Mz[mt_][:, None, :]).reshape(npm, 9); bv = -(Gm @ Pr.ravel())
    x, _ = least_prestress(bv); sig = x[:3 * nf].reshape(nf, 3); u = x[3 * nf:]
    tr_ = 0.5 * (sig[:, 0] + sig[:, 2]); dd = np.sqrt(0.25 * (sig[:, 0] - sig[:, 2]) ** 2 + sig[:, 1] ** 2); s1, s2 = tr_ + dd, tr_ - dd
    qq = 0.5 * (-(s1 + s2) + np.sqrt((s1 - s2) ** 2 + 4)); p = np.cbrt(qq); g1, g2 = p / (s1 + qq), p / (s2 + qq)
    phi = 0.5 * np.arctan2(2 * sig[:, 1], sig[:, 0] - sig[:, 2]); c_, s_ = np.cos(phi), np.sin(phi)
    gm = np.stack([np.stack([g1 * c_ ** 2 + g2 * s_ ** 2, (g1 - g2) * c_ * s_], 1), np.stack([(g1 - g2) * c_ * s_, g1 * s_ ** 2 + g2 * c_ ** 2], 1)], 1)
    Gb = Pm.transpose(0, 2, 1) @ gm @ Pm; Gbar = np.stack([Gb[:, 0, 0], Gb[:, 0, 1], Gb[:, 1, 1]], 1)
    sh2 = Shell(S, F, Gbar, np.zeros(1), h=args.h, pe=args.pe); sh2.set_rest(Gbar, dihedral(X, sh2.H)); sh2.cb = sh.cb; sh2.set_kb()
    theta = dihedral(X, H); tb = theta - u / (2 * sh2.kb); sec2 = 1 / np.cos(theta / 2) ** 2
    fth = lambda tb_: 2 * sh2.kb * (2 * np.tan(theta / 2) - 2 * np.tan(tb_ / 2)) * np.cos(tb_ / 2) ** 4 * sec2 - u
    for _ in range(60):
        ee = 1e-7; step = fth(tb) / ((fth(tb + ee) - fth(tb - ee)) / (2 * ee)); tb = np.clip(tb - step, -np.pi + 1e-6, np.pi - 1e-6)
        if np.abs(step).max() < 1e-14: break
    sh2.set_rest(Gbar, tb); sh2.set_kb(); sh2.Vstar = V0; sh2.Pi = args.pe
    sh2.dhat, sh2.kappa = args.h, args.kappa_s; sh2.local_ranges((X, S), args.h); sh2.cap_far(True)
    sh2.set_magnets(allf, Mz, rc=args.mrc)
    E, g, _ = sh2.energy(X, True)
    say(f'{label}: forward model at the head (field off): force rms per vertex {np.sqrt((g.reshape(-1, 3) ** 2).sum(1).mean()):.2e}, '
        f'dipolar energy {sh2.last_parts[5]:.3e}, prestress strain max {np.abs(1 / np.sqrt(np.r_[g1, g2]) - 1).max():.2e}')
    Kf = (sh2.hessian(X, project=False) + sh2.gas_hessV(X)).tocsr(); c, uu = sh2.gas_rank1(X)
    cen = X.mean(0); R6 = []
    for d in range(3):
        t_ = np.zeros((nv, 3)); t_[:, d] = 1; R6.append(t_.ravel())
    for d in range(3):
        a_ = np.zeros(3); a_[d] = 1; R6.append(np.cross(a_, X - cen).ravel())
    R6 = np.linalg.qr(np.array(R6).T)[0]; Pr6 = lambda z_: z_ - R6 @ (R6.T @ z_)
    lmax = abs(eigsh(Kf, k=1, which='LA', return_eigenvectors=False, tol=1e-3)[0]); sigma = 1e-7 * lmax
    while True:
        fs_ = factor((Kf + sigma * diags(np.ones(3 * nv))).tocsc())
        if fs_ is not None: break
        sigma *= 3
    def inv_op(z_):
        z_ = Pr6(z_); y_ = fs_.solve(z_)
        if c:
            z2 = fs_.solve(uu); y_ = y_ - c * (uu @ y_) / (1 + c * (uu @ z2)) * z2
        return Pr6(y_)
    mu_ = eigsh(LinearOperator(Kf.shape, matvec=inv_op, dtype=float), k=6, which='LA', return_eigenvectors=False, tol=1e-8)
    lam_ = np.sort(1 / mu_ - sigma)
    say(f'{label}: lowest Hessian eigenvalues with the field off {np.round(lam_, 9).tolist()} -> {"STABLE" if lam_.min() > 0 else "UNSTABLE"}')
    return lam_.min() > 0, Gbar, tb, sh2


z = M0.ravel().copy(); lamr = args.lam; t0 = time.time()
if len(TB):
    cap_ = args.mcap if args.mcap else 1e-3
    for b_ in range(len(TB)):
        Tf = TB[b_].reshape(nf, 3); zbest = (cap_ * A_[:, None] * Tf / np.maximum(np.linalg.norm(Tf, axis=1)[:, None], 1e-300)).ravel()
        say(f'  deciding mode {b_}: projected force at the start {TB[b_] @ z:.4g}, largest within the cap {TB[b_] @ zbest:.4g} (required {args.tau})')
for attempt in range(6):
    zs = (args.mcap if args.mcap else 1e-3) * np.median(A_)          # variables in units of the largest allowed moment of a face
    Js = lambda y, l_: (lambda v_, g_: (v_, g_ * zs))(*J(y * zs, l_))
    res = minimize(Js, z / zs, args=(lamr,), jac=True, method='L-BFGS-B', options={'maxiter': 5000, 'maxcor': 30, 'ftol': 1e-15, 'gtol': 1e-12})
    res.x = res.x * zs
    z = res.x; Mz, Pr, bv, lam, P, fz, C = parts(z)
    if len(TB):
        say(f'  projected pulse forces on the deciding modes {np.round(TB @ z, 7).tolist()} (required {args.tau})')
    say(f'fit with lam {lamr:g}: J {res.fun:.4f}; prestress {P:.3e} ({P / P0:.3f} of the imprint), control misfit {C / Cs:.3f} of |f*|^2 '
        f'(imprint {C0 / Cs:.3f}), field force rms {np.sqrt((fz.reshape(-1, 3) ** 2).sum(1).mean()):.3e}, |M| rms {np.sqrt((z @ z) / nf):.2e}; '
        f'{res.nit} iterations, {time.time() - t0:.0f}s')
    ok, Gbar, tb, sh2 = build_and_check(Mz, f'lam {lamr:g}')
    if ok:
        break
    lamr *= 10
mat = np.load(here / 'material_hg_t0.npz')
np.savez_compressed(here / f'material_{args.tag}.npz', Gbar=Gbar, thbar=tb, Vstar=V0, Pi=args.pe, pe=args.pe, dp=0.0,
                    xi=np.zeros((nf, 3)), hs=args.h, kappa_s=args.kappa_s, rc=0.05, mfaces=allf, M=Mz, mrc=args.mrc, b=bdir,
                    Bmag=args.Bmag, cap_far=1, stable=ok, args=json.dumps({'h': args.h, **vars(args)}))
say(f'saved material_{args.tag}.npz (stable with the field off: {ok})')
