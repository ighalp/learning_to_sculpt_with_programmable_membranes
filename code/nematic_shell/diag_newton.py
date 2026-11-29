"""Run a few backward Euler steps of a programme from the head and report each Newton iteration."""
import sys, json, numpy as np
from scipy.sparse import diags
from shellmodel import Shell, here
from spchol import factor
matf = sys.argv[1]; dt = float(sys.argv[2])
geo = np.load(here / 'sphere_map.npz'); Xh, F, S = geo['X'], geo['F'], geo['S']; mat = np.load(here / matf); margs = json.loads(str(mat['args']))
sh = Shell(S, F, mat['Gbar'], mat['thbar'], h=margs['h'], pe=float(mat['pe'])); sh.calibrate_bending(S / np.linalg.norm(S, axis=1).mean())
sh.Vstar = float(mat['Vstar']); sh.Pi = float(mat['Pi']); sh.dhat, sh.kappa, sh.rc = float(mat['hs']), float(mat['kappa_s']), float(mat['rc'])
sh.xi = np.ascontiguousarray(mat['xi']); sh.local_ranges((Xh, S), sh.dhat)
X = Xh.copy(); M = np.repeat(sh.mass, 3)
for step in range(4):
    D = M / dt; Y = X.copy()
    phi = lambda Z: (np.inf if (not np.isfinite(sh.energy(Z)) or sh.crossings(Z) > 0) else sh.energy(Z) + 0.5 * (D * ((Z - X).ravel()) ** 2).sum())
    val = phi(Y); line = []
    for it in range(40):
        E, g, _ = sh.energy(Y, True); r = g + D * (Y - X).ravel()
        f_ = factor((sh.hessian(Y, project=False) + sh.gas_hessV(Y) + diags(D)).tocsc()); proj = f_ is None
        if proj:
            f_ = factor((sh.hessian(Y, project=True) + diags(D * (1 + 1e-6))).tocsc())
        c, u = sh.gas_rank1(Y); z = f_.solve(-r)
        if c:
            z2 = f_.solve(u); z = z - c * (u @ z) / (1 + c * (u @ z2)) * z2
        s = 1.0; why = ''
        for _ in range(30):
            Z = Y + s * z.reshape(-1, 3)
            e_ = sh.energy(Z)
            if not np.isfinite(e_): why = 'inf'; s *= 0.5; continue
            if sh.crossings(Z) > 0: why = 'cross'; s *= 0.5; continue
            if e_ + 0.5 * (D * ((Z - X).ravel()) ** 2).sum() <= val + 1e-4 * s * (r @ z): break
            why = 'armijo'; s *= 0.5
        line.append(f'{np.linalg.norm(r):.1e}{"p" if proj else ""}/s{s:.0e}{("(" + why + ")") if s < 1 else ""}')
        Y = Z; val = phi(Y)
        if np.linalg.norm(r) < 1e-9:
            break
    print(f'step {step} dt {dt}:', ' '.join(line[:14]), '...' if len(line) > 14 else '', flush=True)
    X = Y
