"""Magnetic control patches imprinted at the target.

The shell is held in its target shape (the head, its stress-free cold state) and every control face is magnetized
by a uniform field along the unit vector b0: its moment points along b0 in the target configuration and is locked
into the face frame, m_t = mu_m * Abar_t * (components of b0 in the target frame of face t). During retrieval a
uniform field along b0 turns each face toward the orientation it had in the target. The retrieval field is uniform
and carries no information about the target; the information is in the moments.
Usage: python imprint_control.py MATERIAL.npz OUT.npz --b0 0,0,1 --mu 0.03 [--faces all|front]
"""
import argparse
import numpy as np
from shellmodel import here, gram

ap = argparse.ArgumentParser(); ap.add_argument('material'); ap.add_argument('out')
ap.add_argument('--b0', default='0,0,1'); ap.add_argument('--mu', type=float, default=0.03); ap.add_argument('--faces', default='all')
ap.add_argument('--mrc', type=float, default=0.1)
args = ap.parse_args()
geo = np.load(here / 'sphere_map.npz'); Xh, F = geo['X'], geo['F']
mat = dict(np.load(here / args.material))
b0 = np.array([float(v) for v in args.b0.split(',')]); b0 /= np.linalg.norm(b0)
e1, e2 = Xh[F[:, 1]] - Xh[F[:, 0]], Xh[F[:, 2]] - Xh[F[:, 0]]
u = e1 / np.linalg.norm(e1, axis=1)[:, None]; n = np.cross(e1, e2); n /= np.linalg.norm(n, axis=1)[:, None]; v = np.cross(n, u)
G = mat['Gbar']; Abar = 0.5 * np.sqrt(G[:, 0] * G[:, 2] - G[:, 1] ** 2)
faces = np.arange(len(F)) if args.faces == 'all' else np.flatnonzero(Xh[F].mean(1)[:, 2] > 0.3)
M = args.mu * Abar[faces, None] * np.stack([u[faces] @ b0, v[faces] @ b0, n[faces] @ b0], 1)
mat['mfaces'] = faces; mat['M'] = M; mat['mrc'] = np.array(args.mrc); mat['b0'] = b0; mat['mu_m'] = np.array(args.mu)
np.savez_compressed(here / args.out, **mat)
print(f'{len(faces)} control faces imprinted along {b0}, |m| median {np.median(np.linalg.norm(M, axis=1)):.2e}')
