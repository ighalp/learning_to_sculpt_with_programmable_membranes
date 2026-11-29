"""Movie of a cooling run: the shell (front, side), the target (front, side) and the distance to the target.

Every saved snapshot of release_TAG.npz is aligned to the target by the best proper rigid motion (Kabsch, weights
= rest masses, as in the distance D of the manuscript) and rendered next to the target from the same views. The
last panel colors the shell, seen from the front, by the distance of each vertex to its target position, from 0
(white) to DMAX R (red). Each snapshot is held for HOLD video frames; the last one for 3 s.
Usage: SCULPT_GEO=... python movie_cooling.py MATERIAL.npz TAG OUT.mp4 [--hold 3] [--fps 12] [--dmax 0.1]
"""
import os, argparse, json, subprocess, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from render import paint
from shellmodel import here

ap = argparse.ArgumentParser(); ap.add_argument('material'); ap.add_argument('tag'); ap.add_argument('out')
ap.add_argument('--hold', type=int, default=3); ap.add_argument('--fps', type=int, default=12); ap.add_argument('--dmax', type=float, default=0.1)
args = ap.parse_args()
geo = np.load(here / os.environ.get('SCULPT_GEO', 'sphere_map.npz')); Xh, F = geo['X'], geo['F']
mat = np.load(here / args.material); G = mat['Gbar']; Abar = 0.5 * np.sqrt(G[:, 0] * G[:, 2] - G[:, 1] ** 2)
w = np.bincount(F.ravel(), weights=np.repeat(Abar / 3, 3), minlength=len(Xh)); w /= w.sum()
R = np.sqrt(Abar.sum() / (4 * np.pi))
rel = np.load(here / f'release_{args.tag}.npz'); ts, Xs = rel['t'], rel['X']; ramp = json.loads(str(rel['args']))['ramp']
size = 420; center = w @ Xh; sc = 0.40 * size / np.abs(Xh - center).max()
views = ((0, 0, 1), (1, 0, 0.35))
try:
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 20)
    bfont = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 22)
except OSError:
    font = bfont = ImageFont.load_default()


def align(X):
    a = X - w @ X; b = Xh - w @ Xh
    u, _, v = np.linalg.svd((w[:, None] * a).T @ b); Q = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
    return a @ Q + w @ Xh


def colored(X, d):
    """front view colored by distance (white -> red), flat shading from render.paint with a per-face color"""
    from render import lib
    import ctypes as ct
    view = np.array(views[0], float); view /= np.linalg.norm(view); up = np.array([0, 1.0, 0])
    right = np.cross(up, view); right /= np.linalg.norm(right); upv = np.cross(view, right)
    v = np.ascontiguousarray((X - center) @ np.column_stack([right, upv, view]))
    tri = v[F]; n = np.zeros_like(v)
    for j in F.T:
        np.add.at(n, j, np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
    n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)
    L = np.array([-0.35, 0.45, 0.82]); L /= np.linalg.norm(L); shade = 0.45 + 0.55 * np.maximum(0, n @ L)
    dv = np.clip(d / (args.dmax * R), 0, 1)                          # per-vertex colors, as render.paint
    col = np.stack([np.full_like(dv, 255.0), 255 * (1 - dv), 255 * (1 - dv)], 1) * shade[:, None]
    vv = v.copy(); vv[:, 0] = size / 2 + sc * v[:, 0]; vv[:, 1] = size / 2 - sc * v[:, 1]
    img = np.full((size, size, 3), 255, np.uint8); p = lambda a_: ct.c_void_p(a_.ctypes.data)
    lib.draw(p(img), size, size, p(np.ascontiguousarray(vv)), p(np.ascontiguousarray(col)), p(np.ascontiguousarray(F, np.int32)), len(F))
    return Image.fromarray(img)


tgt = [paint(Xh, F, v, size=size, scale=sc, center=center, color=(190, 205, 225)) for v in views]
labels = ['shell, front', 'shell, side', 'target, front', 'target, side', f'distance to target (0 to {args.dmax} R)']
tmp = Path(tempfile.mkdtemp()); k = 0
for n, (t, X) in enumerate(zip(ts, Xs)):
    Y = align(X); d = np.linalg.norm(Y - Xh, axis=1); D = np.sqrt(w @ d ** 2) / R
    a = 1.0 if ramp <= 0 else min(t / ramp, 1.0)
    pan = [paint(Y, F, v, size=size, scale=sc, center=center) for v in views] + tgt + [colored(Y, d)]
    W = Image.new('RGB', (size * 5, size + 80), 'white'); dr = ImageDraw.Draw(W)
    for j, (im, lab) in enumerate(zip(pan, labels)):
        W.paste(im, (size * j, 70)); dr.text((size * j + 12, 42), lab, fill='black', font=font)
    dr.text((12, 8), f'{args.tag}:  t = {t:7.2f}   activation a = {a:.2f}   D/R = {D:.4f}', fill='black', font=bfont)
    for r in range(args.hold if n < len(ts) - 1 else 3 * args.fps):
        W.save(tmp / f'f{k:05d}.png'); k += 1
    print(f'frame {n}: t {t:.2f}, D/R {D:.4f}', flush=True)
out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(args.fps), '-i', str(tmp / 'f%05d.png'), '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(out)], check=True)
Image.open(tmp / f'f{k - 1:05d}.png').save(out.with_suffix('.png'))
print('wrote', out, 'and', out.with_suffix('.png'))
