"""Nematic programmes derived from a designed material (inverse_design.py) and the ground states they store.

Per face, the programmed metric relative to the sphere reference has principal stretches lam_par >= lam_perp along
the director n (in the sphere tangent plane). Restricted programmes keep the director field and replace the
stretches:
  ratio    lam_par / lam_perp fixed at its area-weighted geometric mean, lam_par lam_perp patterned (patterned
           director and patterned swelling or order),
  aharoni  lam_par = lam, lam_perp = lam^-nu with constant lam, nu (patterned director only, Aharoni et al. 2018),
  clipped  lam_par, lam_perp clipped to an elastomer range [LMIN, LMAX] (patterned director and stretches).
Hebbian charges, rest angles, gas and steric terms are those of the designed material. For each programme the
ground state nearest the head is found by Newton relaxation from the head (static equilibrium; positive definite
Hessian checked by Cholesky), and its distance to the head is reported (material points after rigid alignment).
Usage: python programs.py MATERIAL.npz [LMIN LMAX]
"""
import sys, json
import numpy as np
from scipy.sparse import diags
from shellmodel import Shell, here, gram, dihedral, registered_rms
from spchol import factor

matf = sys.argv[1]; LMIN = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5; LMAX = float(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else 2.0
geo = np.load(here / 'sphere_map.npz'); X, F, S = geo['X'], np.ascontiguousarray(geo['F'], np.int32), geo['S']
mat = np.load(here / matf); margs = json.loads(str(mat['args']))
log = open(here / 'logs' / f'programs_{matf.replace(".npz", "")}.log', 'w')


def say(s):
    print(s, flush=True); log.write(s + '\n'); log.flush()


def frames(Pp):
    e1, e2 = Pp[F[:, 1]] - Pp[F[:, 0]], Pp[F[:, 2]] - Pp[F[:, 0]]
    u = e1 / np.linalg.norm(e1, axis=1)[:, None]; n = np.cross(e1, e2); n /= np.linalg.norm(n, axis=1)[:, None]; v = np.cross(n, u)
    return np.stack([np.stack([(e1 * u).sum(1), (e2 * u).sum(1)], 1), np.stack([(e1 * v).sum(1), (e2 * v).sum(1)], 1)], 1)


Ps = frames(S); Psi = np.linalg.inv(Ps)
G = mat['Gbar']; Gm = np.stack([np.stack([G[:, 0], G[:, 1]], 1), np.stack([G[:, 1], G[:, 2]], 1)], 1)
gs = Psi.transpose(0, 2, 1) @ Gm @ Psi                 # programmed metric in the sphere's orthonormal face frame
w_, V_ = np.linalg.eigh(gs); lam_perp, lam_par = np.sqrt(w_[:, 0]), np.sqrt(w_[:, 1]); n = V_[:, :, 1]; m = V_[:, :, 0]
A = 0.5 * np.abs(np.linalg.det(Ps)); wA = A / A.sum()
q = lambda v: ' '.join(f'{np.quantile(v, p):.3f}' for p in (0, .01, .05, .5, .95, .99, 1))
say(f'{matf}: programmed stretches relative to the sphere, quantiles (0,1,5,50,95,99,100%):\n  lam_par {q(lam_par)}\n  lam_perp {q(lam_perp)}\n'
    f'  anisotropy lam_par/lam_perp {q(lam_par / lam_perp)}; area change lam_par lam_perp {q(lam_par * lam_perp)}\n'
    f'  area share inside [{LMIN}, {LMAX}] for both stretches: {wA @ ((lam_perp >= LMIN) & (lam_par <= LMAX)):.3f}')


def gram_from(l1, l2):
    g = (l1 ** 2)[:, None, None] * n[:, :, None] * n[:, None, :] + (l2 ** 2)[:, None, None] * m[:, :, None] * m[:, None, :]
    Gg = Ps.transpose(0, 2, 1) @ g @ Ps
    return np.stack([Gg[:, 0, 0], Gg[:, 0, 1], Gg[:, 1, 1]], 1)


lp, lq = np.log(lam_par), np.log(lam_perp)
progs = {'designed': (lam_par, lam_perp)}
r = wA @ (lp - lq); c = lp + lq
progs['ratio'] = (np.exp(0.5 * (c + r)), np.exp(0.5 * (c - r)))
best = None
for nu in np.linspace(0.0, 2.0, 401):
    L = (wA @ (lp - nu * lq)) / (1 + nu * nu); res = wA @ ((lp - L) ** 2 + (lq + nu * L) ** 2)
    if best is None or res < best[0]:
        best = (res, nu, L)
_, nu, L = best
progs['aharoni'] = (np.full(len(F), np.exp(L)), np.full(len(F), np.exp(-nu * L)))
progs['clipped'] = (np.clip(lam_par, LMIN, LMAX), np.clip(lam_perp, LMIN, LMAX))
say(f'aharoni fit: lam {np.exp(L):.3f}, nu {nu:.3f} (lam^-nu {np.exp(-nu * L):.3f})')

wv = np.bincount(F.ravel(), weights=np.repeat(0.5 * np.linalg.norm(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]), axis=1) / 3, 3)); wv /= wv.sum()
for name, (l1, l2) in progs.items():
    mis = np.sqrt(wA @ ((np.log(l1) - lp) ** 2 + (np.log(l2) - lq) ** 2))
    sh = Shell(S, F, gram_from(l1, l2), mat['thbar'], h=margs['h'], pe=float(mat['pe']))
    sh.calibrate_bending(S / np.linalg.norm(S, axis=1).mean()); sh.Vstar = float(mat['Vstar']); sh.Pi = float(mat['Pi'])
    sh.dhat, sh.kappa, sh.rc = float(mat['hs']), float(mat['kappa_s']), float(mat['rc'])
    if np.abs(mat['xi']).max() > 0:
        sh.xi = np.ascontiguousarray(mat['xi'])
    Req = np.sqrt(sh.Abar.sum() / (4 * np.pi))
    Y = X.copy(); Dg = np.repeat(sh.mass, 3) * 1e-6; pd = False; it = 0
    for it in range(0 if '--nostatic' in sys.argv else 400):
        E, g, _ = sh.energy(Y, True)
        if np.linalg.norm(g) < 1e-11:
            break
        f_ = factor((sh.hessian(Y, project=False) + sh.gas_hessV(Y) + diags(Dg)).tocsc()); pd = f_ is not None; shift = 1e-4
        while f_ is None:
            f_ = factor((sh.hessian(Y, project=True) + diags(Dg + shift * np.repeat(sh.mass, 3))).tocsc()); shift *= 10
        c_, u_ = sh.gas_rank1(Y); z = f_.solve(-g)
        if c_:
            z2 = f_.solve(u_); z = z - c_ * (u_ @ z) / (1 + c_ * (u_ @ z2)) * z2
        s_ = 1.0
        while s_ > 1e-12:
            Z = Y + s_ * z.reshape(-1, 3)
            if sh.energy(Z) <= E + 1e-4 * s_ * (g @ z) and sh.crossings(Z) == 0:
                break
            s_ *= 0.5
        if s_ <= 1e-12:
            break
        Y = Z
    E, g, V = sh.energy(Y, True)
    say(f'{name}: rms log-metric misfit to the designed programme {mis:.4f}; ground state from the head: {it} Newton steps, '
        f'force {np.linalg.norm(g):.1e}, Hessian positive definite {pd}, D/R to the head {registered_rms(Y, X, wv) / Req:.4f}, '
        f'V/V* {V / sh.Vstar:.4f}, crossings {sh.crossings(Y)}')
    np.savez_compressed(here / f'program_{matf.replace("material_", "").replace(".npz", "")}_{name}.npz', Gbar=gram_from(l1, l2),
                        thbar=mat['thbar'], Vstar=mat['Vstar'], Pi=mat['Pi'], pe=mat['pe'], xi=mat['xi'], hs=mat['hs'],
                        kappa_s=mat['kappa_s'], rc=mat['rc'], args=mat['args'], lam_par=l1, lam_perp=l2, director=n, Xground=Y)
