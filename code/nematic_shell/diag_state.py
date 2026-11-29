"""Newton trace of one backward Euler step from a saved state of a release (material change runs)."""
import sys, json, numpy as np
from scipy.sparse import diags
from shellmodel import Shell, here, matpow_gram, dihedral
from spchol import factor
run, matf, frm, ramp, dt = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
geo = np.load(here / 'sphere_map.npz'); Xh, F, S = geo['X'], geo['F'], geo['S']; mat = np.load(here / matf)
from shellmodel import gram
m0 = {'Gbar': gram(S, F), 'thbar': None} if frm == 'sphere' else np.load(here / frm)
margs = json.loads(str(mat['args']))
z = np.load(here / f'release_{run}.npz'); X = z['X'][-1]; t = z['t'][-1]; a = min(t / ramp, 1)
sh = Shell(S, F, mat['Gbar'], mat['thbar'], h=margs['h'], pe=float(mat['pe'])); sh.calibrate_bending(S / np.linalg.norm(S, axis=1).mean())
th0 = dihedral(S, sh.H) if m0['thbar'] is None else m0['thbar']
sh.set_rest(matpow_gram(m0['Gbar'], mat['Gbar'], a), (1 - a) * th0 + a * mat['thbar']); sh.set_kb()
sh.Vstar = float(mat['Vstar']); sh.Pi = float(mat['Pi']); sh.dhat, sh.kappa, sh.rc = float(mat['hs']), float(mat['kappa_s']), float(mat['rc'])
sh.xi = np.ascontiguousarray(mat['xi']); sh.local_ranges((Xh, S), sh.dhat)
M = np.repeat(sh.mass, 3); D = M / dt; Y = X.copy()
print(f'state t {t:.3f}, a {a:.3f}, max |theta| {np.abs(dihedral(X, sh.H)).max():.3f}')
def phi(Z):
    e = sh.energy(Z); return np.inf if not np.isfinite(e) else e + 0.5 * (D * ((Z - X).ravel()) ** 2).sum()
val = phi(Y)
for it in range(40):
    E, g, _ = sh.energy(Y, True); r = g + D * (Y - X).ravel()
    f_ = factor((sh.hessian(Y, project=False) + sh.gas_hessV(Y) + diags(D)).tocsc()); proj = f_ is None
    if proj:
        f_ = factor((sh.hessian(Y, project=True) + diags(D * (1 + 1e-6))).tocsc())
    c, u = sh.gas_rank1(Y); zz = f_.solve(-r)
    if c:
        z2 = f_.solve(u); zz = zz - c * (u @ zz) / (1 + c * (u @ z2)) * z2
    s, why = 1.0, ''
    for _ in range(30):
        Z = Y + s * zz.reshape(-1, 3); e_ = phi(Z)
        if not np.isfinite(e_): why = 'inf'
        elif sh.crossings(Z) > 0: why = 'cross'
        elif e_ <= val + 1e-4 * s * (r @ zz): break
        else: why = 'armijo'
        s *= 0.5
    print(f'it {it}: |r| {np.linalg.norm(r):.2e} {"projected" if proj else "exact"} step {s:.1e} {why if s < 1 else ""}', flush=True)
    Y = Z; val = phi(Y)
    if np.linalg.norm(r) < 1e-9: break
