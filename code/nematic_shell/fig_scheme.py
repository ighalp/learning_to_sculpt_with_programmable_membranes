"""Figure 1 of the revised manuscript: the programmed nematic shell, its triangulation and the force balance.
(a) frontal patch of the target triangulation (nose and eye), each face with its director (mapped from the sphere to
    the head by the face's deformation gradient), coloured by the anisotropy lam_par / lam_perp of the programme;
(b) one programmed triangle: reference triangle on the sphere, a circle that the spontaneous deformation turns into
    an ellipse with semi-axes lam_par n and lam_perp m, and the resulting rest triangle;
(c) schematic of a hinge (dihedral angle theta_e between faces a, b at edge e = ij) and of a contact between two
    distant patches with anti-aligned Hebbian charges inside the steric range h and the Hebbian range r_c;
(d) force balance at the vertex of the designed head with the largest steric force: membrane, bending, gas, steric
    and Hebbian forces (exact values from the model), drawn in the plane of the two largest, and their sum.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Ellipse, FancyArrowPatch, Circle
from matplotlib.collections import PolyCollection, LineCollection
from shellmodel import Shell, here, gram, dihedral

out = here.parent.parent / 'Shape_memory_closed_head_paper' / 'fig_scheme.png'
geo = np.load(here / 'sphere_map.npz'); X, F, S = geo['X'], np.ascontiguousarray(geo['F'], np.int32), geo['S']
prog = np.load(here / 'program_hg_t0_designed.npz'); mat = np.load(here / 'material_hg_t0.npz')
lp, lq, nd = prog['lam_par'], prog['lam_perp'], prog['director']


def frames(P):
    e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]
    u = e1 / np.linalg.norm(e1, axis=1)[:, None]; nn = np.cross(e1, e2); nn /= np.linalg.norm(nn, axis=1)[:, None]; v = np.cross(nn, u)
    Pm = np.stack([np.stack([(e1 * u).sum(1), (e2 * u).sum(1)], 1), np.stack([(e1 * v).sum(1), (e2 * v).sum(1)], 1)], 1)
    return Pm, u, v


Ps, us, vs = frames(S); Px, ux, vx = frames(X)
Fd = Px @ np.linalg.inv(Ps)                                  # sphere frame -> head frame
dir_head2 = np.einsum('tij,tj->ti', Fd, nd); dir_head2 /= np.linalg.norm(dir_head2, axis=1)[:, None]
dir_head3 = dir_head2[:, :1] * ux + dir_head2[:, 1:] * vx      # director on the head, in 3D

fig = plt.figure(figsize=(12, 10.5))
# ---------------- (a) patch with directors (its window is marked in fig_target.png)
WX, WY = (-0.2, 0.45), (-0.25, 0.42)
ax = fig.add_axes([0.03, 0.53, 0.45, 0.43])
cen = X[F].mean(1); front = X[F][:, :, 2].mean(1) > 0.6
win = front & (np.abs(cen[:, 0] - 0.12) < 0.33) & (cen[:, 1] > -0.25) & (cen[:, 1] < 0.42)
# hidden-face removal: keep faces facing the viewer
nrm = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]); win &= nrm[:, 2] > 0
idx = np.flatnonzero(win); order = np.argsort(cen[idx, 2]); idx = idx[order]
aniso = np.log(lp / lq)
cm = plt.get_cmap('viridis'); col = cm(np.clip(aniso[idx] / 1.5, 0, 1))
shade = 0.55 + 0.45 * np.clip(nrm[idx, 2] / np.linalg.norm(nrm[idx], axis=1), 0, 1)
col[:, :3] = col[:, :3] * shade[:, None] + (1 - shade[:, None])
ax.add_collection(PolyCollection(X[F[idx]][:, :, :2], facecolors=col, edgecolors=(0.15, 0.15, 0.15, 0.7), linewidths=0.4))
L = 0.45 * np.sqrt(0.5 * np.linalg.norm(nrm[idx], axis=1))
seg = np.stack([cen[idx, :2] - L[:, None] * dir_head3[idx, :2], cen[idx, :2] + L[:, None] * dir_head3[idx, :2]], 1)
ax.add_collection(LineCollection(seg, colors='white', linewidths=1.1))
ax.set_xlim(-0.2, 0.45); ax.set_ylim(-0.25, 0.42); ax.set_aspect('equal'); ax.axis('off')
sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, 1.5)); cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.01)
cb.set_label(r'$\ln(\lambda_\parallel/\lambda_\perp)$')
ax.set_title('(a) triangulation and programmed directors (eye and nose)', fontsize=11, loc='left')

# ---------------- (b) one programmed triangle
ax = fig.add_axes([0.55, 0.55, 0.42, 0.40]); ax.set_aspect('equal'); ax.axis('off')
t = idx[np.argmax(aniso[idx] * (L > np.median(L)))]
P0 = np.c_[[0, 0], Ps[t]].T                                   # sphere triangle vertices in its frame (2D)
Fm = Fd[t]                                                    # map sphere frame -> head frame (rest triangle)
R = np.linalg.svd(Fm)[0]                                       # rotate the rest triangle back for display: show U^T F = diag V^T
Fdisp = R.T @ Fm
P1 = (Fdisp @ P0.T).T
c0 = P0.mean(0); P0c = P0 - c0; P1c = P1 - P1.mean(0)
sc = 1 / np.abs(np.r_[P0c, P1c]).max()
P0c *= sc; P1c *= sc
off0, off1 = np.array([-1.3, 0]), np.array([1.3, 0])
ax.add_patch(Polygon(P0c + off0, closed=True, fc=(0.85, 0.85, 0.85), ec='k'))
ax.add_patch(Polygon(P1c + off1, closed=True, fc=(0.95, 0.85, 0.7), ec='k'))
n2 = nd[t] / np.linalg.norm(nd[t]); m2 = np.array([-n2[1], n2[0]]); r = 0.28
ax.add_patch(Circle(off0, r, fill=False, ec='C0', lw=1.5))
ang = np.degrees(np.arctan2(*(Fdisp @ n2)[::-1]))
ax.add_patch(Ellipse(off1, 2 * r * lp[t], 2 * r * lq[t], angle=ang, fill=False, ec='C0', lw=1.5))
for v_, c_ in ((n2, 'C3'), (m2, 'C2')):
    ax.annotate('', xy=off0 + r * v_, xytext=off0, arrowprops=dict(arrowstyle='->', color=c_, lw=1.5))
ax.annotate('', xy=off1 + r * lp[t] * (Fdisp @ n2) / np.linalg.norm(Fdisp @ n2), xytext=off1, arrowprops=dict(arrowstyle='->', color='C3', lw=1.5))
ax.annotate('', xy=off1 + r * lq[t] * (Fdisp @ m2) / np.linalg.norm(Fdisp @ m2), xytext=off1, arrowprops=dict(arrowstyle='->', color='C2', lw=1.5))
ax.text(*(off0 + r * n2 * 1.25), r'$n$', color='C3', fontsize=12); ax.text(*(off0 + r * m2 * 1.35), r'$m$', color='C2', fontsize=12)
ax.text(off1[0] - 0.35, -0.95, rf'$\lambda_\parallel={lp[t]:.2f},\ \lambda_\perp={lq[t]:.2f}$', fontsize=11)
ax.annotate('', xy=(0.35, 0), xytext=(-0.35, 0), arrowprops=dict(arrowstyle='-|>', lw=2, color='k'))
ax.text(-0.42, 0.12, 'cooling:\nnematic order', fontsize=10)
ax.text(off0[0] - 0.75, -0.95, 'reference triangle on the sphere', fontsize=10)
ax.text(off1[0] - 0.6, 0.85, r'programmed rest triangle $\bar G_t$', fontsize=10)
ax.set_xlim(-2.4, 2.4); ax.set_ylim(-1.1, 1.05)
ax.set_title('(b) programme of one triangle', fontsize=11, loc='left')

# ---------------- (c) hinge and contact (schematic)
ax = fig.add_axes([0.03, 0.05, 0.45, 0.42]); ax.set_aspect('equal'); ax.axis('off')
i_, j_ = np.array([0.0, -0.6]), np.array([0.0, 0.6]); k_ = np.array([-1.0, 0.0]); l_ = np.array([0.85, 0.35])
ax.add_patch(Polygon([i_, j_, k_], fc=(0.9, 0.85, 0.75), ec='k')); ax.add_patch(Polygon([j_, i_, l_], fc=(0.8, 0.75, 0.65), ec='k'))
for p_, s_ in ((i_, 'i'), (j_, 'j'), (k_, 'k'), (l_, 'l')):
    ax.plot(*p_, 'ko', ms=4); ax.text(p_[0] + 0.05, p_[1] + 0.05, s_, fontsize=11)
ax.text(-0.45, 0.0, 'a', fontsize=12); ax.text(0.3, 0.1, 'b', fontsize=12)
ax.annotate('', xy=(-0.4, 0.75), xytext=(-0.4, 0.15), arrowprops=dict(arrowstyle='->', color='C0'))
ax.annotate('', xy=(0.55, 0.85), xytext=(0.3, 0.3), arrowprops=dict(arrowstyle='->', color='C0'))
ax.text(-0.15, 0.95, r'$\theta_e$ (rest $\bar\theta_e$)', color='C0', fontsize=11)
ax.text(-1.15, -1.0, r'hinge $e=ij$: $k_e\,\cos^4\!\frac{\bar\theta_e}{2}\,(2\tan\frac{\theta_e}{2}-2\tan\frac{\bar\theta_e}{2})^2$', fontsize=10)
# contact
x0 = 1.9
ax.plot([x0, x0 + 1.6], [0.45, 0.45], 'k-', lw=2); ax.plot([x0, x0 + 1.6], [-0.05, -0.05], 'k-', lw=2)
ax.fill_between([x0, x0 + 1.6], -0.05, 0.45, color='C1', alpha=0.12)
ax.text(x0 + 0.05, 0.13, r'gap $d<h$: steric repulsion', fontsize=9)
ax.annotate('', xy=(x0 + 0.5, 0.75), xytext=(x0 + 0.5, 0.5), arrowprops=dict(arrowstyle='->', color='C3', lw=1.6))
ax.annotate('', xy=(x0 + 0.5, -0.35), xytext=(x0 + 0.5, -0.1), arrowprops=dict(arrowstyle='->', color='C3', lw=1.6))
ax.text(x0 + 0.58, 0.62, r'$\xi_s$', color='C3', fontsize=12); ax.text(x0 + 0.58, -0.3, r'$\xi_t=-c\,\xi_s$', color='C3', fontsize=12)
ax.text(x0 - 0.1, 1.0, r'$(\xi_s\!\cdot\!\xi_t)\,\varphi(|c_s-c_t|)<0$: adhesion within $r_c$', fontsize=10)
ax.text(x0 + 0.9, 0.55, 'patch s (upper lip)', fontsize=9); ax.text(x0 + 0.95, -0.42, 'patch t (lower lip)', fontsize=9)
ax.set_xlim(-1.2, 4.0); ax.set_ylim(-1.2, 1.2)
ax.set_title('(c) bending at a hinge; Hebbian contact and steric repulsion', fontsize=11, loc='left')

# ---------------- (d) force balance at a contact vertex of the designed head
sh = Shell(S, F, mat['Gbar'], mat['thbar'], h=0.02, pe=float(mat['pe'])); sh.calibrate_bending(S / np.linalg.norm(S, axis=1).mean())
sh.Vstar = float(mat['Vstar']); sh.Pi = float(mat['Pi']); sh.local_ranges((X, S), float(mat['hs']))
def grad(dhat, xi, kb_on=True, mem_on=True, gas_on=True):
    sh.dhat = dhat; sh.kappa = float(mat['kappa_s']); sh.rc = float(mat['rc']); sh.xi = xi
    kb = sh.kb.copy()
    if not kb_on: sh.kb = np.zeros_like(kb)
    wf = sh.wf.copy()
    if not mem_on: sh.wf = np.zeros_like(wf)
    pe, Pi = sh.pe, sh.Pi
    if not gas_on: sh.pe, sh.Pi = 0.0, 0.0
    g = sh.energy(X, True)[1].reshape(-1, 3)
    sh.kb, sh.wf, sh.pe, sh.Pi = kb, wf, pe, Pi
    return g
xi = np.ascontiguousarray(mat['xi']); hs = float(mat['hs'])
g_all = grad(hs, xi)
f_mem = -grad(0.0, None, kb_on=False, gas_on=False)
f_bend = -grad(0.0, None, mem_on=False, gas_on=False)
f_gas = -(grad(0.0, None, kb_on=False, mem_on=False, gas_on=True))
f_ster = -(grad(hs, None, kb_on=False, mem_on=False, gas_on=False))
f_hebb = -(grad(0.0, xi, kb_on=False, mem_on=False, gas_on=False))
v = np.argmax(np.linalg.norm(f_ster, axis=1))
comps = [('membrane', f_mem[v], 'C0'), ('bending', f_bend[v], 'C2'), ('gas', f_gas[v], 'C7'), ('steric', f_ster[v], 'C1'), ('Hebbian', f_hebb[v], 'C3')]
tot = sum(c[1] for c in comps)
Fm_ = np.array([c[1] for c in comps]); U = np.linalg.svd(Fm_, full_matrices=False)[2][:2]      # plane of the two largest directions
ax = fig.add_axes([0.55, 0.08, 0.43, 0.36]); ax.set_aspect('equal')
scale = np.abs(Fm_ @ U.T).max()
for name, f_, c_ in comps:
    p = U @ f_ / scale
    if np.linalg.norm(p) > 1e-3:
        ax.annotate('', xy=p, xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=c_, lw=2))
        q = p / np.linalg.norm(p); ax.text(*(p + 0.22 * q + np.array([0, 0.12 * (1 if name in ('membrane', 'steric') else -1)])),
                f'{name}\n{np.linalg.norm(f_):.1e}', color=c_, fontsize=9, ha='center', va='center')
ax.plot(0, 0, 'ko', ms=6)
ax.text(-1.25, -0.85, f'vertex at the outer corner of an eye\nresidual |sum of forces| = {np.linalg.norm(tot):.1e}\n(gas force zero: pressure balanced at the head)', fontsize=10)
np.save(here / 'fig_scheme_marks.npy', np.r_[WX, WY, X[v]])
ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.0, 0.8); ax.axis('off')
ax.set_title('(d) force balance at a contact vertex of the designed head', fontsize=11, loc='left')
print('vertex', v, X[v], {n: float(np.linalg.norm(f)) for n, f, _ in comps}, 'sum', float(np.linalg.norm(tot)), 'all-grad', float(np.linalg.norm(g_all[v])))
fig.savefig(out, dpi=170)
print(out)
