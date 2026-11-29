"""Open nematic patch: start, step 80 and step 240 with the least-squares twist, step 240 with the printed factor, scan."""
import numpy as np
from render import paint, strip
t = np.load('open_sheet/target.npz'); h, f = t['x'], t['f']
cross = np.cross(h[f[:, 1]] - h[f[:, 0]], h[f[:, 2]] - h[f[:, 0]]); mass = np.bincount(f.ravel(), weights=np.repeat(np.linalg.norm(cross, axis=1) / 6, 3)); mass /= mass.sum()
hc = h - mass @ h
def align(x):
    x = x - mass @ x; U, sv, V = np.linalg.svd((x * mass[:, None]).T @ hc); return x @ (U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V)
X2 = np.load('open_sheet/passive_f2.npz')['X']; X4 = np.load('open_sheet/passive_f4.npz')['X']
view = (0.36, 0.03, 0.93); sc = 0.42 * 300 / np.abs(hc).max(); p = lambda x: paint(x, f, view, scale=sc, center=np.zeros(3))
strip([p(align(X2[0])), p(align(X2[80])), p(align(X2[-1])), p(align(X4[-1])), p(hc)],
      ['start (nearly flat)', 'step 80, least-squares twist', 'step 240, least-squares twist', 'step 240, printed factor', 'scanned patch'],
      font_size=14).save('../../Shape_memory_closed_head_paper/fig_open_patch.png')
