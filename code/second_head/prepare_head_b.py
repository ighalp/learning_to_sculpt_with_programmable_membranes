"""Head B: smooth closed surface from the bust of Napoleon I (F. J. Bosio, threedscans.com).

1. orientation as head A (face +z, up +y; napoleon_oriented.npz), cut below the chin at y = CUT (raw units),
2. scale to the height of head A and centre on its centroid (same convention as fig_target.py),
3. close the neck by screened Poisson reconstruction (depth DEPTH), which also removes detail below the mesh
   resolution of the target (hair curls), then light Taubin smoothing,
4. keep the largest connected component; write head_b_surface.npz (v, f) with quality checks.
Usage: python prepare_head_b.py [DEPTH]
"""
import sys
from pathlib import Path
import numpy as np
import pymeshlab

here = Path(__file__).resolve().parent
CUT = 30.0; DEPTH = int(sys.argv[1]) if len(sys.argv) > 1 else 8
A = np.load(here.parent / 'hebbian_equilibrium' / 'headmesh9600.npz')['X']
z = np.load(here / 'napoleon_oriented.npz'); V, F = z['v'], z['f']
keep = (V[F][:, :, 1] > CUT).all(1); F = F[keep]
used = np.unique(F); remap = -np.ones(len(V), int); remap[used] = np.arange(len(used)); V = V[used]; F = remap[F]
hA = A[:, 1].max() - A[:, 1].min(); hB = V[:, 1].max() - CUT
V = V * (hA / hB); V = V - V.mean(0) + A.mean(0)
ms = pymeshlab.MeshSet(); ms.add_mesh(pymeshlab.Mesh(vertex_matrix=V, face_matrix=F))
ms.compute_normal_per_vertex()
ms.generate_surface_reconstruction_screened_poisson(depth=DEPTH, preclean=True)
ms.apply_coord_taubin_smoothing(stepsmoothnum=10)
ms.generate_splitting_by_connected_components() if hasattr(ms, 'generate_splitting_by_connected_components') else None
# pick the largest mesh in the set
best = max(range(ms.mesh_number()), key=lambda i: ms.mesh(i).face_number())
m = ms.mesh(best); Vs, Fs = m.vertex_matrix(), m.face_matrix()
E = np.sort(np.concatenate([Fs[:, [0, 1]], Fs[:, [1, 2]], Fs[:, [2, 0]]]), axis=1); ue, c = np.unique(E, axis=0, return_counts=True)
chi = len(Vs) - len(ue) + len(Fs)
print(f'head B surface: {len(Vs)} vertices, {len(Fs)} faces, boundary edges {(c == 1).sum()}, non-manifold {(c > 2).sum()}, '
      f'Euler characteristic {chi} (2 = sphere), bbox {Vs.min(0).round(3)} {Vs.max(0).round(3)}; head A bbox {A.min(0).round(3)} {A.max(0).round(3)}')
np.savez_compressed(here / 'head_b_surface.npz', v=Vs, f=Fs)
