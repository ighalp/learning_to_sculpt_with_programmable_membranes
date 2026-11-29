"""Reproduce the first steps of a stalled run and report what blocks the line search."""
import sys, json, numpy as np
from scipy.sparse import diags
from shellmodel import Shell, gram, dihedral, here
from spchol import factor
matf, start = sys.argv[1], sys.argv[2]
geo = np.load(here / 'sphere_map.npz'); Xh, F, S = geo['X'], geo['F'], geo['S']; mat = np.load(here / matf); margs = json.loads(str(mat['args']))
sh = Shell(S, F, mat['Gbar'], mat['thbar'], h=margs['h'], pe=float(mat['pe'])); sh.calibrate_bending(S / np.linalg.norm(S, axis=1).mean())
sh.Vstar = float(mat['Vstar']); sh.Pi = float(mat['Pi']); sh.dhat, sh.kappa, sh.rc = float(mat['hs']), float(mat['kappa_s']), float(mat['rc']); sh.xi = np.ascontiguousarray(mat['xi'])
X = (S if start == 'sphere' else Xh).copy(); M = np.repeat(sh.mass, 3)
import ctypes as ct
from shellmodel import clib, ptr
clib.contact_marks.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
for k in range(60):
    dt = 1e-6; D = M / dt; Y = X.copy()
    E, g, _ = sh.energy(Y, True); r = g + D * (Y - X).ravel()
    f_ = factor((sh.hessian(Y, project=False) + sh.gas_hessV(Y) + diags(D)).tocsc())
    if f_ is None:
        f_ = factor((sh.hessian(Y, project=True) + diags(D)).tocsc())
    z = f_.solve(-r).reshape(-1, 3)
    # find the largest step without a crossing
    s = 1.0
    while s > 1e-14 and sh.crossings(Y + s * z) > 0:
        s *= 0.5
    th = dihedral(Y, sh.H)
    if s < 1:
        Z = Y + 2 * s * z; mark = np.zeros(sh.nv, np.int32)
        n = clib.contact_marks(sh.nf, ptr(np.ascontiguousarray(Z)), ptr(sh.F), ptr(mark))
        vs = np.flatnonzero(mark)
        print(f'step {k}: crossing appears at step fraction {2 * s:.2e}; {n} crossing pairs, vertices {vs[:12].tolist()}; '
              f'max |theta| {np.abs(th).max():.3f}, hinges with |theta| > 2.5: {(np.abs(th) > 2.5).sum()}')
        # are the marked vertices within 3 rings of each other?
        ex = set()
        for v in vs[:12]:
            ex |= set(sh.exidx[sh.exptr[v]:sh.exptr[v + 1]].tolist())
        print('   all marked vertices within 3 rings of each other:', set(vs[:12].tolist()) <= ex)
        break
    X = Y + z
    if k % 10 == 0:
        print(f'step {k}: ok, max |theta| {np.abs(th).max():.3f}, |grad| {np.linalg.norm(g):.2e}')
