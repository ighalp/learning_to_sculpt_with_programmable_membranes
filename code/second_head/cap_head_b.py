"""Close head B at the neck: remove the Poisson surface below the cut plane, extend the neck straight down (rings
of the boundary loop, projected onto the cut plane and translated in -y) so that the chin-to-bottom distance equals
that of head A, and fan-triangulate the last ring from its centroid (normal -y). Rewrites head_b_surface.npz from
head_b_poisson_raw.npz. Usage: python cap_head_b.py [NECK_EXTRA] [YCUT]"""
import sys
import numpy as np
from pathlib import Path
here = Path(__file__).resolve().parent
P = np.load(here / 'head_b_poisson_raw.npz'); V, F = P['v'].copy(), P['f']; ycut = float(sys.argv[2]) if len(sys.argv) > 2 else float(np.load(here / 'head_b_surface.npz')['ycut'])
keep = (V[F][:, :, 1] > ycut).all(1); F = F[keep]
used = np.unique(F); remap = -np.ones(len(V), int); remap[used] = np.arange(len(used)); V = V[used]; F = remap[F]
# boundary loop(s)
E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
key = {tuple(e) for e in E}
bd = [e for e in E if (e[1], e[0]) not in key]                 # directed boundary edges (face orientation)
nxt = {a: b for a, b in bd}
loops = []; seen = set()
for a in nxt:
    if a in seen: continue
    loop = [a]; seen.add(a); b = nxt[a]
    while b != a and b not in seen:
        loop.append(b); seen.add(b); b = nxt[b]
    loops.append(loop)
loops.sort(key=len, reverse=True); print('boundary loops', [len(l) for l in loops][:5])
# small loops (holes) are closed by fans as well; all boundary vertices projected to the plane only for the main loop
newF = [F]; Vl = list(V)
extra = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
for li, loop in enumerate(loops):
    if li == 0:
        for v in loop: Vl[v] = np.array([V[v][0], ycut, V[v][2]])
        # neck extension: rings below the cut, the face orientation kept (boundary edge a->b, quad a, b, b', a')
        nring = max(1, int(np.ceil(extra / 0.03))) if extra > 0 else 0
        prev = list(loop)
        for r in range(1, nring + 1):
            cur = []
            for v in loop:
                p = Vl[v].copy(); p[1] = ycut - extra * r / nring; cur.append(len(Vl)); Vl.append(p)
            L_ = len(loop)
            quads = [[prev[(k + 1) % L_], prev[k], cur[k]] for k in range(L_)] + [[prev[(k + 1) % L_], cur[k], cur[(k + 1) % L_]] for k in range(L_)]
            newF.append(np.array(quads)); prev = cur
        loop = prev
    c = np.mean([Vl[v] for v in loop], 0); ci = len(Vl); Vl.append(c)
    # boundary edges run a->b along face orientation; the cap face (b, a, c) keeps the surface consistently oriented
    newF.append(np.array([[loop[(k + 1) % len(loop)], loop[k], ci] for k in range(len(loop))]))
V = np.array(Vl); F = np.concatenate(newF)
Ec = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1); ue, cnt = np.unique(Ec, axis=0, return_counts=True)
cB = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); cen = V[F].mean(1)
cap = (np.abs(cen[:, 1] - ycut) < 1e-9)
print(f'closed: {len(V)} vertices, {len(F)} faces, boundary edges {(cnt == 1).sum()}, non-manifold {(cnt > 2).sum()}, '
      f'Euler characteristic {len(V) - len(ue) + len(F)}; cap faces {cap.sum()}, of which pointing down {(cB[cap, 1] < 0).mean():.3f}')
np.savez_compressed(here / 'head_b_surface.npz', v=V, f=F, ycut=ycut, bottom=ycut - extra)
