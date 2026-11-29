"""Figure 3: the two scanned heads (source scan, closed at the neck) and the triangulations used as targets (9,600 faces for A, 9,582 for B),
front and side views. Visible triangle edges are drawn from a face-index z-buffer."""
import ctypes as ct
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from render import paint, lib
from shellmodel import here

out = here.parent.parent / 'Shape_memory_closed_head_paper' / 'fig_target.png'
scan = np.load(here.parent / 'full_scan' / 'atlas' / 'scan.npz'); Vs, Fs = scan['v'], scan['f']
geo = np.load(here / 'sphere_map.npz'); X, F = geo['X'], geo['F']
size = 560; center = X.mean(0); sc = 0.42 * size / np.abs(X - center).max()
p = lambda a: ct.c_void_p(a.ctypes.data)
lib.draw_ids.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int]


def project(P, view, up=(0, 1, 0)):
    view = np.asarray(view, float); view /= np.linalg.norm(view)
    right = np.cross(up, view); right /= np.linalg.norm(right); upv = np.cross(view, right)
    v = np.ascontiguousarray((P - center) @ np.column_stack([right, upv, view]))
    v[:, 0] = size / 2 + sc * v[:, 0]; v[:, 1] = size / 2 - sc * v[:, 1]
    return v


def wire(P, Fm, view):
    img = np.asarray(paint(P, Fm, view, size=size, scale=sc, center=center)).copy()
    ids = np.full(size * size, -1, np.int32); f32 = np.ascontiguousarray(Fm, np.int32)
    lib.draw_ids(p(ids), size, size, p(project(P, view)), p(f32), len(Fm))
    ids = ids.reshape(size, size)
    edge = np.zeros_like(ids, bool)
    edge[:, :-1] |= (ids[:, :-1] != ids[:, 1:]) & (ids[:, :-1] >= 0) & (ids[:, 1:] >= 0)
    edge[:-1, :] |= (ids[:-1, :] != ids[1:, :]) & (ids[:-1, :] >= 0) & (ids[1:, :] >= 0)
    img[edge] = (0.45 * img[edge]).astype(np.uint8)
    return Image.fromarray(img)


views = ((0, 0, 1), (1, 0, 0.35))
panels = [paint(Vs, Fs, v, size=size, scale=sc, center=center) for v in views] + [wire(X, F, v) for v in views]
# window of Fig. 1a and the contact vertex of Fig. 1d, marked on the front view of the triangulation
mk = np.load(here / 'fig_scheme_marks.npy'); vxy = project(np.array([[mk[0], mk[2], 2.0], [mk[1], mk[3], 2.0], mk[4:7]]), views[0])
dr = ImageDraw.Draw(panels[2])
dr.rectangle([vxy[0, 0], vxy[1, 1], vxy[1, 0], vxy[0, 1]], outline=(214, 39, 40), width=3)
dr.ellipse([vxy[2, 0] - 9, vxy[2, 1] - 9, vxy[2, 0] + 9, vxy[2, 1] + 9], outline=(255, 127, 14), width=3)
labels = ['scan, front', 'scan, side', 'target triangulation, front', 'target triangulation, side']
# second scan: bust of Napoleon I by F. J. Bosio (marble, before 1807), Nouveau Musee National de Monaco, threedscans.com; oriented like head A, cut below the chin, scaled to
# the height of head A and aligned with its centre
zb = np.load(here.parent / 'second_head' / 'napoleon_oriented.npz'); Vb, Fb = zb['v'], zb['f']
CUT = 30.0
keep = (Vb[Fb][:, :, 1] > CUT).all(1); Fb = Fb[keep]
hA = X[:, 1].max() - X[:, 1].min(); hB = Vb[Fb.ravel(), 1].max() - CUT
Vb = Vb * (hA / hB); Vb = Vb - np.r_[Vb[Fb.ravel()].mean(0)] + X.mean(0)
gB = np.load(here / 'sphere_map_B.npz'); XB, FB = gB['X'], gB['F']          # own triangulation of head B (remesh_head_b.py)
# place triangulation B at the same position as the displayed scan B (similarity fit of the centroids and scale)
cB = Vb[Fb.ravel()].mean(0); XB = XB - XB.mean(0) + cB
panelsB = [paint(Vb, Fb, v, size=size, scale=sc, center=center) for v in views] + [wire(XB, FB, v) for v in views]
labelsB = labels
try:
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 22)
except OSError:
    font = ImageFont.load_default()
H0 = 46
W = Image.new('RGB', (size * 4, 2 * (size + H0) + 40), 'white'); d = ImageDraw.Draw(W)
try:
    bfont = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', 26)
except OSError:
    bfont = font
for row, (pans, labs, title) in enumerate(((panelsB, labelsB, '(a) head A'), (panels, labels, '(b) head B'))):   # head A = Napoleon bust, head B = Lee Perry-Smith scan
    y0 = row * (size + H0 + 20)
    d.text((12, y0 + 4), title, fill='black', font=bfont)
    for k, (im, lab) in enumerate(zip(pans, labs)):
        W.paste(im, (size * k, y0 + H0)); d.text((size * k + 160, y0 + 10), lab, fill='black', font=font)
W.save(out); print(out)
