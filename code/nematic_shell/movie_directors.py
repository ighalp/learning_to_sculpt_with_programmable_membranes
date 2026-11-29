"""Movie and figure: nematic directors and magnetic moments carried by the shell during a cooling run.

Director of face t: the direction of the larger programmed stretch, i.e. the eigenvector u (in the face's edge
coordinates) of Gbar u = lambda^2 G_sphere u with the larger eigenvalue. It is fixed in the material, so in any
state X it is drawn as u_1 e_1(X) + u_2 e_2(X), with e_1, e_2 the current edge vectors of the face (the affine map of
the face carries the material line along). Magnetic moment of face t: m_t = M^1 u_hat + M^2 v_hat + M^3 n_hat in the
current face frame (u_hat along the first edge, n_hat the normal), drawn as an arrow of fixed length colored by |M_t|.
Only faces visible from the view are drawn, one per cell of a pixel grid.
Panels: (1) shell, front, with directors; (2) shell, side, with directors; (3) shell, front, with magnetic moments;
(4) the target head A (triangulated) with its directors.
Usage: SCULPT_GEO=sphere_map_B.npz python movie_directors.py MATERIAL.npz TAG OUT.mp4 OUT_FIG.png [--tmax 120]
"""
import os, sys, json, argparse, subprocess, tempfile, ctypes as ct
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from render import paint, lib
from shellmodel import here, gram

ap = argparse.ArgumentParser(); ap.add_argument('material'); ap.add_argument('tag'); ap.add_argument('out'); ap.add_argument('fig')
ap.add_argument('--tmax', type=float, default=120.0); ap.add_argument('--grid', type=int, default=9)
args = ap.parse_args()
geo = np.load(here / os.environ.get('SCULPT_GEO', 'sphere_map.npz')); Xh, F, S = geo['X'], np.ascontiguousarray(geo['F'], np.int32), geo['S']
mat = np.load(here / args.material); Gb = mat['Gbar']; M = mat['M']; Mn = np.linalg.norm(M, axis=1)
Abar = 0.5 * np.sqrt(Gb[:, 0] * Gb[:, 2] - Gb[:, 1] ** 2); w = np.bincount(F.ravel(), weights=np.repeat(Abar / 3, 3), minlength=len(Xh)); w /= w.sum()
R = np.sqrt(Abar.sum() / (4 * np.pi))
# reference director coordinates
Gs = gram(S, F)
def m2(a): return np.stack([np.stack([a[:, 0], a[:, 1]], 1), np.stack([a[:, 1], a[:, 2]], 1)], 1)
ev, U = np.linalg.eig(np.linalg.solve(m2(Gs), m2(Gb))); ev, U = ev.real, U.real
u_dir = U[np.arange(len(F)), :, np.argmax(ev, 1)]                       # (nf, 2) edge coordinates of the director
lam_par = np.sqrt(ev.max(1)); lam_perp = np.sqrt(ev.min(1))
rel = np.load(here / f'release_{args.tag}.npz'); ts, Xs = rel['t'], rel['X']; ramp = json.loads(str(rel['args']))['ramp']
size = 420; center = w @ Xh; sc = 0.40 * size / np.abs(Xh - center).max()
VF, VS = (0, 0, 1.0), (1, 0, 0.35)
try:
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 18)
    bfont = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 20)
except OSError:
    font = bfont = ImageFont.load_default()
BLUE = [(132, 185, 243), (81, 156, 237), (37, 125, 224), (27, 100, 190), (15, 74, 150), (14, 61, 126)]   # sequential ramp 250..700


def basis(view, up=(0, 1, 0)):
    view = np.asarray(view, float); view /= np.linalg.norm(view); right = np.cross(up, view); right /= np.linalg.norm(right)
    return np.column_stack([right, np.cross(view, right), view])


def proj(P, view):
    v = (P - center) @ basis(view); return np.stack([size / 2 + sc * v[..., 0], size / 2 - sc * v[..., 1]], -1)


def visible(X, view):
    ids = np.full(size * size, -1, np.int32); v = np.ascontiguousarray(np.c_[proj(X, view), ((X - center) @ basis(view))[:, 2]])
    p = lambda a_: ct.c_void_p(a_.ctypes.data)
    lib.draw_ids(p(ids), size, size, p(v), p(F), len(F)); ids = ids.reshape(size, size)
    g = args.grid; pick = ids[g // 2::g, g // 2::g].ravel(); return np.unique(pick[pick >= 0])


def align(X):
    a = X - w @ X; b = Xh - w @ Xh
    u, _, v = np.linalg.svd((w[:, None] * a).T @ b); Q = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
    return a @ Q + w @ Xh


def frames(X):
    e1, e2 = X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]; c = X[F].mean(1)
    d = u_dir[:, :1] * e1 + u_dir[:, 1:] * e2; d /= np.linalg.norm(d, axis=1)[:, None]
    uh = e1 / np.linalg.norm(e1, axis=1)[:, None]; nh = np.cross(e1, e2); nh /= np.linalg.norm(nh, axis=1)[:, None]; vh = np.cross(nh, uh)
    m = M[:, :1] * uh + M[:, 1:2] * vh + M[:, 2:] * nh; m /= np.maximum(np.linalg.norm(m, axis=1)[:, None], 1e-300)
    return c, d, m


def panel(X, view, kind, color=(225, 200, 175)):
    im = paint(X, F, view, size=size, scale=sc, center=center, color=color); dr = ImageDraw.Draw(im)
    c, d, m = frames(X); vis = visible(X, view); L = 0.032 * R
    if kind == 'dir':
        a, b = proj(c[vis] - L * d[vis], view), proj(c[vis] + L * d[vis], view)
        for (x0, y0), (x1, y1) in zip(a, b):
            dr.line([(x0, y0), (x1, y1)], fill=(14, 61, 126), width=2)
    else:
        a, b = proj(c[vis], view), proj(c[vis] + 2 * L * m[vis], view); q = np.clip(Mn[vis] / np.quantile(Mn, 0.99), 0, 1)
        for (x0, y0), (x1, y1), qq in zip(a, b, q):
            col = BLUE[int(round(qq * (len(BLUE) - 1)))]; dr.line([(x0, y0), (x1, y1)], fill=col, width=2)
            dx, dy = x1 - x0, y1 - y0; n_ = np.hypot(dx, dy) + 1e-9; ux, uy = dx / n_, dy / n_
            dr.polygon([(x1, y1), (x1 - 5 * ux + 3 * uy, y1 - 5 * uy - 3 * ux), (x1 - 5 * ux - 3 * uy, y1 - 5 * uy + 3 * ux)], fill=col)
    return im


tgt = panel(Xh, VF, 'dir', color=(190, 205, 225))
labels = ['shell, front: nematic directors', 'shell, side: nematic directors', 'shell, front: magnetic moments', 'target head A: directors']
tmp = Path(tempfile.mkdtemp()); k = 0; top = 70; sel = np.flatnonzero(ts <= args.tmax)
for n in (sel if not os.environ.get('FIG_ONLY') else []):
    t = float(ts[n]); Y = align(Xs[n]); D = np.sqrt(w @ ((Y - Xh) ** 2).sum(1)) / R; a = 1.0 if ramp <= 0 else min(t / ramp, 1.0)
    W = Image.new('RGB', (4 * size, size + top), 'white'); dr = ImageDraw.Draw(W)
    for j, im in enumerate([panel(Y, VF, 'dir'), panel(Y, VS, 'dir'), panel(Y, VF, 'mag'), tgt]):
        W.paste(im, (j * size, top)); dr.text((j * size + 10, 42), labels[j], fill='black', font=font)
    dr.text((10, 8), f'head A, uncontrolled cooling:  t = {t:7.2f}   activation a = {a:.2f}   D/R = {D:.4f}', fill='black', font=bfont)
    for r in range(4 if n != sel[-1] else 36):
        W.save(tmp / f'f{k:05d}.png'); k += 1
    print(f'frame {n}: t {t:.2f}', flush=True)
if not os.environ.get('FIG_ONLY'):
  subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '12', '-i', str(tmp / 'f%05d.png'), '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', args.out], check=True)
  print('wrote', args.out)
# figure: directors (top row) and magnetic moments (bottom row) at four times
times = [0.0, 5.0, 10.0, float(ts[sel[-1]])]
Wf = Image.new('RGB', (4 * size, 2 * size + 4 * 40), 'white'); dr = ImageDraw.Draw(Wf)
dr.text((10, 8), '(a) nematic directors (direction of the larger programmed stretch), carried by the shell', fill='black', font=font)
for j, t in enumerate(times):
    n = max(0, np.searchsorted(ts, t, side='right') - 1); Y = align(Xs[n]); D = np.sqrt(w @ ((Y - Xh) ** 2).sum(1)) / R
    dr.text((j * size + 10, 44), f't = {ts[n]:.1f},  D/R = {D:.3f}', fill='black', font=bfont)
    Wf.paste(panel(Y, VF, 'dir'), (j * size, 80)); Wf.paste(panel(Y, VF, 'mag'), (j * size, 3 * 40 + size))
dr.text((10, size + 90), '(b) magnetic moments (arrows of fixed length, darker = larger |M|)', fill='black', font=font)
dr.text((10, 26 + 0), '', fill='black', font=font)
Wf.save(args.fig); print('wrote', args.fig)
print(f'programmed stretches relative to the sphere: larger {np.quantile(lam_par, [0.01, 0.5, 0.99]).round(3)}, smaller {np.quantile(lam_perp, [0.01, 0.5, 0.99]).round(3)}')
