"""Shared setup for the Hebbian equilibrium program.

Mesh: the 9,600-face, 4,802-vertex registered mesh of the paper's experiments (head9600.npz). The target
surface S is the radial graph of the registered scan's outer radius: X_v = d_v rho(d_v), where rho is the
outer ray intersection with the scan (registered_scan.npz). The archived target vertices lie on S to 1e-7.
Set MESH=5120 in the environment to use the 5,120-face icosphere target instead.
"""
import os
from pathlib import Path
import ctypes as ct
import numpy as np
from server import Engine

root = Path(__file__).resolve().parent
if os.environ.get('MESH') == '5120':
    T = np.load(root / 'target5120.npz'); R, F, X = T['R'], T['F'], T['X']
    LMIN, LMAX = .04, .27
else:
    T = np.load(root / 'head9600.npz'); R, F, X = T['R'], T['F'], T['X']
    LMIN, LMAX = .015, .27     # bond-length bounds bracketing every target edge: zero mesh penalty at the target
SCAN = np.load(root.parent / 'matched_head' / 'registered_scan.npz')
J = 8.0                        # interaction scale of the paper
MEMBRANE = dict(area=80, tension=0, gas=5, exterior=5, bulk=100, mobility=.0002, gasGamma=5 / 3, kappa=.15,
                epsilon=0, meshTangentialDrag=1, meshFlipRate=0, meshPortals=1)
THETA = .004


def engine(x, u, Q=None, dt=4e-6, seed=1, law=4, phi=None, theta=THETA, faces=None):
    """Engine with vertex positions x, unit pointer vectors u and charges Q (N x P); pair law 4 by default."""
    e = Engine(); e.lib.set_pair_law(law); e.lib.fbp_particle_mobility(ct.c_double(.1))
    N = len(u)
    if phi is None:
        phi = np.zeros((N, N)) if Q is None else (J / N) * (Q @ Q.T)
    phi = np.array(phi, float); np.fill_diagonal(phi, 0)
    m = dict(MEMBRANE, dt=dt, seed=seed)
    e.initialize(dict(reference=R.tolist(), vertices=np.asarray(x).tolist(), faces=(F if faces is None else faces).tolist(),
                      positions=np.asarray(u).tolist(), phi=phi.tolist(), params=dict(temperature=theta, membrane=m),
                      scenarioSettings=dict(remesh_interval=0, bending_discretization='steiner')))
    e.set_gompper_kroll(0, seed + 9181, 1.67, 1., LMIN, LMAX)
    return e


def vertex_normals(x, faces=None):
    Fc = F if faces is None else faces
    fn = np.cross(x[Fc[:, 1]] - x[Fc[:, 0]], x[Fc[:, 2]] - x[Fc[:, 0]])
    n = np.zeros_like(x)
    for k in range(3):
        np.add.at(n, Fc[:, k], fn)
    return n / np.linalg.norm(n, axis=1)[:, None]


def rms(a):
    return float(np.sqrt((np.asarray(a) ** 2).sum(-1).mean()))


def on_surface(d):
    """Points of S along unit directions d, with the unit normal of S there (scan triangle normal)."""
    v, f = SCAN['v'], SCAN['f']
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    e1, e2 = b - a, c - a
    fn = np.cross(e1, e2); fn /= np.linalg.norm(fn, axis=1)[:, None]
    rad = np.full(len(d), -np.inf); nrm = np.zeros((len(d), 3))
    for s in range(0, len(d), 32):
        dd = d[s:s + 32]
        p = np.cross(dd[:, None, :], e2[None]); det = (e1[None] * p).sum(2)
        inv = 1 / np.where(np.abs(det) > 1e-14, det, np.nan)
        tv = -a[None]; uu = (tv * p).sum(2) * inv
        q = np.cross(tv, e1[None]); vv = (dd[:, None, :] * q).sum(2) * inv; t = (e2[None] * q).sum(2) * inv
        t = np.where((uu >= -1e-9) & (vv >= -1e-9) & (uu + vv <= 1 + 1e-9) & (t > 0), t, -np.inf)
        k = t.argmax(1); rad[s:s + 32] = t[np.arange(len(dd)), k]
        nn = fn[k]; nrm[s:s + 32] = nn * np.sign((nn * dd).sum(1))[:, None]
    assert np.isfinite(rad).all()
    return d * rad[:, None], nrm
