"""Milestone 1: with no charges, can sliding the vertices along the target surface S remove the
membrane's tangential forces? Projected descent: each vertex moves along the S-tangential part of its
membrane force and is put back on S along its new direction. Connectivity fixed.
Usage: python relax_membrane.py ITERATIONS STEP
"""
import sys, time
import numpy as np
from common import *

iters = int(sys.argv[1]) if len(sys.argv) > 1 else 200
step = float(sys.argv[2]) if len(sys.argv) > 2 else 5e-4          # largest vertex move per iteration
u = np.load(root / 'archived_fit_u.npz')['u'][:2]                  # two placeholder particles, zero charges
FLIP = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0             # fraction of edges tried per iteration
faces = F.copy(); rng = np.random.default_rng(3); flips = 0
x = X.copy(); d = x / np.linalg.norm(x, axis=1)[:, None]
x, N_S = on_surface(d)


def quality(x):
    a, b, c = x[faces[:, 0]], x[faces[:, 1]], x[faces[:, 2]]
    return 2 * np.sqrt(3) * np.linalg.norm(np.cross(b - a, c - a), axis=1) / (
        ((b - a) ** 2).sum(1) + ((c - b) ** 2).sum(1) + ((a - c) ** 2).sum(1))


t0 = time.time(); hist = []
for k in range(iters + 1):
    e = engine(x, u, theta=1e-12, faces=faces)
    if FLIP > 0 and k > 0:
        Ed = np.unique(np.sort(np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1), axis=0)
        for a_, b_ in Ed[rng.random(len(Ed)) < FLIP]:
            flips += e.lib.try_link(int(a_), int(b_)) == 1
        faces = np.array(e.output()['faces'])
        e = engine(x, u, theta=1e-12, faces=faces)
    f = -np.array(e.output()['gradX'])
    fn = (f * N_S).sum(1); ft = f - fn[:, None] * N_S
    if k % 5 == 0 or k == iters:
        q = quality(x)
        np.savez_compressed(root / f'relaxed_membrane9600_flip{FLIP}.npz', x=x, faces=faces, hist=np.array(hist))
        print(f'iter {k:4d}: S-tangential RMS {rms(ft):.4f}, S-normal RMS {rms(fn[:, None]):.4f}, quality min {q.min():.3f}, '
              f'max vertex shift from target {np.linalg.norm(x - X, axis=1).max():.4f}, flips {flips}, {time.time() - t0:.0f}s', flush=True)
        hist.append((k, rms(ft), rms(fn[:, None]), q.min()))
    if k == iters:
        break
    eta = step / max(np.linalg.norm(ft, axis=1).max(), 1e-12)
    d = x + eta * ft; d /= np.linalg.norm(d, axis=1)[:, None]
    x, N_S = on_surface(d)
np.savez_compressed(root / f'relaxed_membrane9600_flip{FLIP}.npz', x=x, faces=faces, hist=np.array(hist))
