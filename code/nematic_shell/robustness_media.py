"""Movie and figure of the robustness experiments of head A, the bust (uncontrolled cooling from the sphere).

Runs (release_TAG.npz, all on sphere_map_B.npz): the reference cooling mlB_cool, two starts with smooth random
dents of the sphere (rms 0.01 R; rB_init1, rB_init2), two programmes with random fabrication errors (about 2% in
the stretches and the director of every face, 0.02 rad in every rest angle; rB_fab1, rB_fab2) and a cooling three
times faster (ramp 3; rB_ramp3). Every state is aligned to the designed head A by the best proper rigid motion
(weights = rest masses); D/R as in the manuscript.
Movie: one row per run (reference, dented start 1, fabrication errors 1, fast cooling), columns shell front,
shell side and the shell colored by distance to the head (white 0 to red DMAX R); common time axis, each run shown
in its latest saved state at that time.
Figure fig_robustness.png: (a) D/R against time for all six runs; (b) the four runs at t = 0, 2.5, 5, 10, 20, 75,
front view colored by distance.
Usage: SCULPT_GEO=sphere_map_B.npz python robustness_media.py OUT_MOVIE.mp4 OUT_FIG.png
"""
import os, sys, json, subprocess, tempfile, ctypes as ct
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from render import paint, lib
from shellmodel import here

out_movie, out_fig = sys.argv[1], sys.argv[2]
geo = np.load(here / os.environ.get('SCULPT_GEO', 'sphere_map_B.npz')); Xh, F = geo['X'], geo['F']
mat = np.load(here / 'material_mlB.npz'); G = mat['Gbar']; Abar = 0.5 * np.sqrt(G[:, 0] * G[:, 2] - G[:, 1] ** 2)
w = np.bincount(F.ravel(), weights=np.repeat(Abar / 3, 3), minlength=len(Xh)); w /= w.sum(); R = np.sqrt(Abar.sum() / (4 * np.pi))
RUNS = [('mlB_cool', 'reference', '#257de0', '-'), ('rB_init1', 'dented start,\nseed 1', '#f47230', '-'),
        ('rB_init2', 'dented start,\nseed 2', '#f47230', '--'), ('rB_fab1', 'fabrication\nerrors, seed 1', '#00b894', '-'),
        ('rB_fab2', 'fabrication\nerrors, seed 2', '#00b894', '--'), ('rB_ramp3', 'cooling 3x faster', '#f2a600', '-')]
SHOW = ['mlB_cool', 'rB_init1', 'rB_fab1', 'rB_ramp3']
data = {tag: np.load(here / f'release_{tag}.npz') for tag, *_ in RUNS}
DMAX = 0.1; size = 300; center = w @ Xh; sc = 0.40 * size / np.abs(Xh - center).max()
views = ((0, 0, 1), (1, 0, 0.35))
try:
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 18)
    bfont = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 20)
except OSError:
    font = bfont = ImageFont.load_default()


def align(X):
    a = X - w @ X; b = Xh - w @ Xh
    u, _, v = np.linalg.svd((w[:, None] * a).T @ b); Q = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
    return a @ Q + w @ Xh


def colored(X, d):
    view = np.array(views[0], float); up = np.array([0, 1.0, 0]); right = np.cross(up, view); upv = np.cross(view, right)
    v = np.ascontiguousarray((X - center) @ np.column_stack([right, upv, view])); tri = v[F]; n = np.zeros_like(v)
    for j in F.T:
        np.add.at(n, j, np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
    n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)
    L = np.array([-0.35, 0.45, 0.82]); L /= np.linalg.norm(L); shade = 0.45 + 0.55 * np.maximum(0, n @ L)
    dv = np.clip(d / (DMAX * R), 0, 1); col = np.stack([np.full_like(dv, 255.0), 255 * (1 - dv), 255 * (1 - dv)], 1) * shade[:, None]
    vv = v.copy(); vv[:, 0] = size / 2 + sc * v[:, 0]; vv[:, 1] = size / 2 - sc * v[:, 1]
    img = np.full((size, size, 3), 255, np.uint8); p = lambda a_: ct.c_void_p(a_.ctypes.data)
    lib.draw(p(img), size, size, p(np.ascontiguousarray(vv)), p(np.ascontiguousarray(col)), p(np.ascontiguousarray(F, np.int32)), len(F))
    return Image.fromarray(img)


def state_at(tag, t):
    z = data[tag]; k = max(0, np.searchsorted(z['t'], t, side='right') - 1); return float(z['t'][k]), z['X'][k]


def D_of(X):
    Y = align(X); d = np.linalg.norm(Y - Xh, axis=1); return Y, d, np.sqrt(w @ d ** 2) / R


label = {tag: lab for tag, lab, *_ in RUNS}
# ---------------- movie
times = np.r_[np.arange(0, 10, 0.25), np.arange(10, 76, 1.0)] if not os.environ.get('FIG_ONLY') else []
tmp = Path(tempfile.mkdtemp()); k = 0; LW = 230; top = 70
cols = ['shell, front', 'shell, side', 'distance to head A (0 to 0.1 R)']
for fi, t in enumerate(times):
    W = Image.new('RGB', (LW + 3 * size, top + len(SHOW) * (size + 10)), 'white'); dr = ImageDraw.Draw(W)
    dr.text((12, 8), f'head A, uncontrolled cooling (programme on by t = 10, or t = 3 for fast cooling):  t = {t:6.2f}', fill='black', font=bfont)
    for j, c in enumerate(cols):
        dr.text((LW + j * size + 10, 40), c, fill='black', font=font)
    for r, tag in enumerate(SHOW):
        ts, X = state_at(tag, t); Y, d, D = D_of(X); y0 = top + r * (size + 10)
        pan = [paint(Y, F, v, size=size, scale=sc, center=center) for v in views] + [colored(Y, d)]
        for j, im in enumerate(pan):
            W.paste(im, (LW + j * size, y0))
        dr.text((10, y0 + size / 2 - 30), label[tag], fill='black', font=font)
        dr.text((10, y0 + size / 2), f'D/R = {D:.4f}', fill='black', font=font)
    for rep in range(2 if fi < len(times) - 1 else 36):
        W.save(tmp / f'f{k:05d}.png'); k += 1
if len(times):
  subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '12', '-i', str(tmp / 'f%05d.png'), '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', out_movie], check=True)
  print('wrote', out_movie, flush=True)
# ---------------- figure
snap_t = [0, 2.5, 5, 10, 20, None]          # None: last saved state of the run up to t = 80
fig = plt.figure(figsize=(12, 9.6))
ax = fig.add_axes([0.08, 0.72, 0.55, 0.25])
for tag, lab, colr, ls in RUNS:
    L_ = data[tag]['log']; tt, DD = L_[:, 0], L_[:, 5]; m = tt <= 80
    ax.plot(tt[m], DD[m], color=colr, ls=ls, lw=2, label=lab)
ax.set_yscale('log'); ax.set_xlabel('time $t$'); ax.set_ylabel('$D/R$ to head A'); ax.set_xlim(0, 80)
ax.grid(True, which='major', color='#e6e6e6', lw=0.8); ax.spines[['top', 'right']].set_visible(False)
ax.axvline(10, color='#9c9c9c', lw=1, ls=':'); ax.text(10.5, ax.get_ylim()[1] * 0.6, 'programme fully on', color='#555555', fontsize=9)
ax.legend(frameon=False, fontsize=9, loc='center left', bbox_to_anchor=(1.02, 0.5), title='the curves after t = 10 lie on top of each other', title_fontsize=8.5); ax.set_title('(a)', loc='left', fontweight='bold')
for r, tag in enumerate(SHOW):
    for j, t in enumerate(snap_t):
        ts, X = state_at(tag, 80.0 if t is None else t); Y, d, D = D_of(X)
        axi = fig.add_axes([0.11 + j * 0.148, 0.45 - r * 0.145, 0.14, 0.14]); axi.imshow(np.asarray(colored(Y, d))[20:-20, 30:-30]); axi.axis('off')
        axi.set_title(f'D/R {D:.3f}' if t is not None else f't = {ts:.0f}: D/R {D:.4f}', fontsize=8.5, pad=1)
        if r == 0:
            axi.text(0.5, 1.2, f't = {t:g}' if t is not None else 'end of run', transform=axi.transAxes, ha='center', fontsize=10)
    fig.text(0.01, 0.45 - r * 0.145 + 0.07, label[tag], fontsize=9, va='center')
fig.text(0.08, 0.635, '(b)', fontweight='bold', fontsize=12)
fig.savefig(out_fig, dpi=150); print('wrote', out_fig)
