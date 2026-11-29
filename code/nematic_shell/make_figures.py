"""Figures for the revised closed-shell manuscript.
  fig_release_<tag>.png   snapshots of a release (front and side views) next to the target head
  fig_curves.png          distance to the head and energy terms against time for the listed releases
  fig_programme.png       the nematic programme on the head: anisotropy lam_par / lam_perp, area change, and the
                          Hebbian contact faces (charge magnitude)
Usage: python make_figures.py MATERIAL.npz TAG1 [TAG2 ...]
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from render import paint, strip
from shellmodel import here, registered_rms

out = here.parent.parent / 'Shape_memory_closed_head_paper'
matf, tags = sys.argv[1], sys.argv[2:]
geo = np.load(here / 'sphere_map.npz'); Xh, F, S = geo['X'], geo['F'], geo['S']
mat = np.load(here / matf)
area = 0.5 * np.linalg.norm(np.cross(Xh[F[:, 1]] - Xh[F[:, 0]], Xh[F[:, 2]] - Xh[F[:, 0]]), axis=1)
w = np.bincount(F.ravel(), weights=np.repeat(area / 3, 3)); w /= w.sum(); Req = np.sqrt(area.sum() / (4 * np.pi))


def align(X):
    a = X - w @ X; b = Xh - w @ Xh; u, _, v = np.linalg.svd((w[:, None] * a).T @ b)
    return a @ (u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v) + w @ Xh


for tag in tags:
    z = np.load(here / f'release_{tag}.npz'); t, Xs = z['t'], z['X']
    picks = np.unique(np.r_[0, np.searchsorted(t, [t[-1] * f for f in (1e-3, 1e-2, 1e-1)]), len(t) - 1].clip(0, len(t) - 1))
    sc = 0.42 * 300 / np.abs(Xh - Xh.mean(0)).max()
    rows = []
    for view in ((0, 0, 1), (1, 0, 0)):
        ims = [paint(align(Xs[k]), F, view, scale=sc, center=Xh.mean(0)) for k in picks] + [paint(Xh, F, view, scale=sc, center=Xh.mean(0))]
        labs = [f't = {t[k]:.3g}, D/R = {registered_rms(Xs[k], Xh, w) / Req:.3f}' for k in picks] + ['target head']
        rows.append(strip(ims, labs))
    from PIL import Image
    W = Image.new('RGB', (rows[0].width, rows[0].height * 2), 'white'); W.paste(rows[0], (0, 0)); W.paste(rows[1], (0, rows[0].height))
    W.save(out / f'fig_release_{tag}.png')

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for tag in tags:
    z = np.load(here / f'release_{tag}.npz'); L = z['log']
    ax[0].loglog(L[:, 0], L[:, 5], label=tag)
    ax[1].loglog(L[:, 0], L[:, 2], label=f'{tag} membrane'); ax[1].loglog(L[:, 0], np.maximum(L[:, 3], 1e-12), '--', label=f'{tag} bending')
ax[0].set_xlabel('time'); ax[0].set_ylabel('distance to the head D/R'); ax[0].legend(fontsize=8)
ax[1].set_xlabel('time'); ax[1].set_ylabel('energy'); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(out / 'fig_curves.png', dpi=160)

if 'lam_par' in mat.files:
    lp, lq = mat['lam_par'], mat['lam_perp']
    from render import lib as rlib
    import ctypes as ct
    cm = plt.get_cmap('viridis')
    def colored(vals, lo, hi, view):
        c = (np.clip((vals - lo) / (hi - lo), 0, 1)); vc = np.zeros(len(Xh)); cnt = np.zeros(len(Xh))
        for k in range(3):
            np.add.at(vc, F[:, k], c); np.add.at(cnt, F[:, k], 1)
        rgb = (np.array([cm(x)[:3] for x in vc / cnt]) * 255)
        return paint(Xh, F, view, color=(255, 255, 255)), rgb
    # simple per-vertex colouring through the shading colour: render three panels with matplotlib instead
    fig = plt.figure(figsize=(11, 3.6))
    for k, (vals, title, lo, hi) in enumerate(((np.log(lp / lq), 'log anisotropy  ln(lam_par / lam_perp)', 0, 2),
                                                (np.log(lp * lq), 'log area change  ln(lam_par lam_perp)', -1.5, 1.5),
                                                (np.linalg.norm(mat['xi'], axis=1), 'Hebbian charge |xi|', 0, np.quantile(np.linalg.norm(mat['xi'], axis=1), .99) + 1e-12))):
        a3 = fig.add_subplot(1, 3, k + 1, projection='3d')
        tri = Xh[F]; from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        pc = Poly3DCollection(tri[:, :, [0, 2, 1]], facecolors=cm(np.clip((vals - lo) / (hi - lo), 0, 1)), edgecolor='none')
        a3.add_collection3d(pc); a3.set_xlim(-1, 1); a3.set_ylim(-1, 1.2); a3.set_zlim(-1.1, 1.2); a3.view_init(10, 70); a3.set_axis_off()
        a3.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(out / 'fig_programme.png', dpi=160)
