"""Fabrication errors in a programme: every face's rest metric is replaced by G^{1/2} exp(EPS N) G^{1/2} (N a random
symmetric 2x2 matrix with standard normal entries, in an orthonormal frame of the rest metric), i.e. random relative
errors of order EPS/2 in the two stretches and the director, and every rest angle gets an error of ETH (rad).
Usage: python perturb_material.py IN.npz OUT.npz --eps 0.04 --eth 0.02 --seed 1"""
import argparse
import numpy as np
from scipy.linalg import expm, sqrtm
from shellmodel import here
ap = argparse.ArgumentParser(); ap.add_argument('inp'); ap.add_argument('out')
ap.add_argument('--eps', type=float, default=0.04); ap.add_argument('--eth', type=float, default=0.02); ap.add_argument('--seed', type=int, default=1)
a = ap.parse_args(); rng = np.random.default_rng(a.seed); m = dict(np.load(here / a.inp)); G = m['Gbar']; Gn = np.empty_like(G)
for t in range(len(G)):
    g = np.array([[G[t, 0], G[t, 1]], [G[t, 1], G[t, 2]]]); r = np.real(sqrtm(g))
    n = rng.standard_normal(3); N = np.array([[n[0], n[1] / np.sqrt(2)], [n[1] / np.sqrt(2), n[2]]])
    gp = r @ expm(a.eps * N) @ r; Gn[t] = [gp[0, 0], gp[0, 1], gp[1, 1]]
m['Gbar'] = Gn; m['thbar'] = m['thbar'] + a.eth * rng.standard_normal(len(m['thbar']))
np.savez_compressed(here / a.out, **m)
ls = np.log(np.linalg.eigvalsh(np.stack([np.stack([Gn[:, 0], Gn[:, 1]], 1), np.stack([Gn[:, 1], Gn[:, 2]], 1)], 1)) /
            np.linalg.eigvalsh(np.stack([np.stack([G[:, 0], G[:, 1]], 1), np.stack([G[:, 1], G[:, 2]], 1)], 1))) / 2
print(f'wrote {a.out}: rms relative stretch error about {np.sqrt((ls ** 2).mean()):.4f}, rest-angle error {a.eth} rad')
