"""Figure 1 of the revised manuscript: what a nematic elastomer is and how the shell model discretizes it.
(a) isotropic network (high temperature): crosslinked chains carrying rod-like mesogens in random orientations;
(b) nematic network (low temperature): mesogens aligned along the director n, chains elongated along n; a square
    of the sheet becomes a rectangle with stretches lam_par > 1 along n and lam_perp < 1 across;
(c) a radial director pattern on a flat disk: on cooling the radius grows by lam_par and the circumference by
    lam_perp < lam_par, so the disk becomes a cone (Gaussian curvature from the metric alone);
(d) the discrete model: a triangulated closed surface (a sphere patch from our mesh), each triangle with its
    director n_t and stretches, hinges with rest angles; one triangle and one hinge highlighted.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle, Polygon, FancyArrowPatch
from matplotlib.collections import PolyCollection, LineCollection
from shellmodel import here

out = here.parent.parent / 'Shape_memory_closed_head_paper' / 'fig_nematic.png'
rng = np.random.default_rng(3)
fig = plt.figure(figsize=(12.5, 9.2))


def network(ax, aligned, Lx, Ly, nchain=9):
    """schematic polymer network with side-chain-like mesogens; aligned: nematic (along x)"""
    for c in range(nchain):
        y0 = (c + 0.5) / nchain * Ly
        if aligned:
            x = np.linspace(0.03 * Lx, 0.97 * Lx, 60); y = y0 + 0.012 * Ly * np.sin(9 * x / Lx * np.pi + c)
        else:                                                          # random coil filling the box
            ang = np.cumsum(rng.normal(0, 0.9, 60)); stp = 0.045 * Lx
            pts = np.cumsum(np.c_[np.cos(ang), np.sin(ang)] * stp, 0)
            pts -= pts.mean(0); pts[:, 0] += rng.uniform(0.3, 0.7) * Lx; pts[:, 1] += y0
            x, y = np.clip(pts[:, 0], 0.04 * Lx, 0.96 * Lx), np.clip(pts[:, 1], 0.03 * Ly, 0.97 * Ly)
        ax.plot(x, y, color=(0.35, 0.35, 0.35), lw=1.2, zorder=1)
        for k in range(4, 60, 7):
            ang = 0.0 + rng.normal(0, 0.12) if aligned else rng.uniform(0, np.pi)
            ax.add_patch(Ellipse((x[k], y[k]), 0.075 * Lx / (1 if aligned else 1.2), 0.022 * Lx, angle=np.degrees(ang), fc='C0', ec='none', zorder=2))
        if c > 0:                                                    # crosslinks to the previous chain
            for k in (12, 41):
                xp, yp = prev[0][k], prev[1][k]
                ax.plot([x[k], xp], [y[k], yp], color='C3', lw=1.0, zorder=0); ax.plot(x[k], y[k], 'o', color='C3', ms=3, zorder=3)
        prev = (x, y)
    ax.add_patch(Rectangle((0, 0), Lx, Ly, fill=False, ec='k', lw=1.5))
    ax.set_xlim(-0.15, 1.75); ax.set_ylim(-0.25, 1.25); ax.set_aspect('equal'); ax.axis('off')


lpar, lperp = 1.4, 0.75
ax = fig.add_axes([0.02, 0.52, 0.30, 0.43]); network(ax, False, 1.0, 1.0)
ax.set_title('(a) isotropic network, high temperature', fontsize=11, loc='left')
ax.text(0.0, -0.17, 'mesogens (blue) in random orientations;\ncrosslinked chains (red links)', fontsize=9)
ax = fig.add_axes([0.36, 0.52, 0.30, 0.43]); network(ax, True, lpar, lperp, nchain=7)
ax.annotate('', xy=(lpar + 0.25, lperp / 2), xytext=(lpar + 0.05, lperp / 2), arrowprops=dict(arrowstyle='-|>', lw=2, color='C3'))
ax.text(lpar + 0.12, lperp / 2 + 0.07, r'$n$', color='C3', fontsize=13)
ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec='0.6', ls='--', lw=1))
ax.text(0.02, lperp + 0.32, r'$\lambda_\parallel=%.1f$ along $n$, $\lambda_\perp=%.2f$ across' % (lpar, lperp), fontsize=10)
ax.text(0.0, -0.17, 'mesogens aligned along the director $n$;\nthe square (dashed) becomes a rectangle', fontsize=9)
ax.set_title('(b) nematic network, low temperature', fontsize=11, loc='left')
fig.text(0.315, 0.74, 'cooling\n' + r'$\longrightarrow$' + '\n' + r'$\longleftarrow$' + '\nheating', ha='center', va='center', fontsize=10)

# (c) radial director on a disk -> cone
ax = fig.add_axes([0.70, 0.60, 0.13, 0.30]); ax.set_aspect('equal'); ax.axis('off')
th = np.linspace(0, 2 * np.pi, 200); ax.plot(np.cos(th), np.sin(th), 'k', lw=1.2)
for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
    for r0 in (0.25, 0.55, 0.82):
        ax.plot([r0 * np.cos(a) - 0.08 * np.cos(a), r0 * np.cos(a) + 0.08 * np.cos(a)], [r0 * np.sin(a) - 0.08 * np.sin(a), r0 * np.sin(a) + 0.08 * np.sin(a)], color='C0', lw=1.5)
ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1)
ax.text(-1.0, -1.45, 'flat disk, radial director', fontsize=9)
fig.text(0.845, 0.78, 'cooling\n' + r'$\longrightarrow$', ha='center', fontsize=10)
ax3 = fig.add_axes([0.85, 0.55, 0.15, 0.40], projection='3d')
R_ = lpar; slope = np.sqrt(max(1 - (lperp / lpar) ** 2, 0))
rr, tt = np.meshgrid(np.linspace(0, 1, 12), np.linspace(0, 2 * np.pi, 48))
rho = rr * lperp; zz = -rr * lpar * slope
ax3.plot_surface(rho * np.cos(tt), rho * np.sin(tt), zz, color=(0.95, 0.85, 0.7), edgecolor=(0.5, 0.5, 0.5, 0.4), lw=0.3)
ax3.set_box_aspect((1, 1, 1)); ax3.view_init(18, 30); ax3.set_axis_off()
ax3.set_xlim(-0.8, 0.8); ax3.set_ylim(-0.8, 0.8); ax3.set_zlim(-1.4, 0.2)
fig.text(0.86, 0.555, 'cone: radius $\\times\\lambda_\\parallel$,\ncircumference $\\times\\lambda_\\perp$', fontsize=9)
fig.text(0.70, 0.955, '(c) a director pattern makes shape', fontsize=11)

# (d) discretization on a closed triangulated surface: whole sphere with a window, and the zoomed patch
geo = np.load(here / 'sphere_map.npz'); S, F = geo['S'], geo['F']; prog = np.load(here / 'program_hg_t0_designed.npz')
nd = prog['director']
e1, e2 = S[F[:, 1]] - S[F[:, 0]], S[F[:, 2]] - S[F[:, 0]]
u = e1 / np.linalg.norm(e1, axis=1)[:, None]; nrm = np.cross(e1, e2); nrm /= np.linalg.norm(nrm, axis=1)[:, None]; v = np.cross(nrm, u)
d3 = nd[:, :1] * u + nd[:, 1:] * v
cen = S[F].mean(1); ar = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
# choose a window centre with fairly uniform triangles, facing the viewer
cand = np.flatnonzero(ar > np.quantile(ar, 0.4)); c_dir = cen[cand[np.argmax(cen[cand] @ np.array([0.2, 0.6, 0.77]))]]
view = c_dir / np.linalg.norm(c_dir)
right = np.cross([0, 0, 1] if abs(view[2]) < 0.9 else [1, 0, 0], view); right /= np.linalg.norm(right); up = np.cross(view, right)
P2 = lambda P: np.stack([P @ right, P @ up], -1)
vis = nrm @ view > 0.02; idx = np.flatnonzero(vis); idx = idx[np.argsort(cen[idx] @ view)]
shade = 0.55 + 0.45 * (nrm[idx] @ view).clip(0, 1)
col = np.c_[shade[:, None] * np.array([[0.93, 0.84, 0.72]]), np.ones(len(idx))]
ax = fig.add_axes([0.02, 0.06, 0.2, 0.36]); ax.set_aspect('equal'); ax.axis('off')
ax.add_collection(PolyCollection(P2(S[F[idx]]), facecolors=col, edgecolors=(0.3, 0.3, 0.3, 0.5), linewidths=0.15))
Rs = np.linalg.norm(S, axis=1).mean(); W = 0.17 * Rs
ax.add_patch(Rectangle((-W, -W), 2 * W, 2 * W, fill=False, ec='C3', lw=1.5))
ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25)
ax.text(1.05, 0.55, 'zoom\n' + r'$\longrightarrow$', fontsize=10, color='C3')
ax.text(-1.2, -1.45, 'closed triangulated sheet\n(stress-free sphere, 9,600 triangles)', fontsize=9)
ax = fig.add_axes([0.24, 0.05, 0.36, 0.40]); ax.set_aspect('equal'); ax.axis('off')
inw = idx[(np.abs(P2(cen[idx])) < 1.15 * W).all(1)]
ax.add_collection(PolyCollection(P2(S[F[inw]]), facecolors=(0.95, 0.88, 0.78), edgecolors=(0.25, 0.25, 0.25), linewidths=0.8))
L = 0.33 * np.sqrt(ar[inw])
seg = np.stack([P2(cen[inw] - L[:, None] * d3[inw]), P2(cen[inw] + L[:, None] * d3[inw])], 1)
ax.add_collection(LineCollection(seg, colors='C0', linewidths=1.8))
t0 = inw[np.argmin(np.linalg.norm(P2(cen[inw]) - np.array([-0.25 * W, 0.2 * W]), axis=1))]
ax.add_patch(Polygon(P2(S[F[t0]]), closed=True, fc=(1, 0.8, 0.8), ec='C3', lw=2.5, zorder=3))
ax.plot(*P2(S[F[t0][[1, 2]]]).T, color='C2', lw=4, zorder=4)
pt = P2(cen[t0]); ax.annotate(r'triangle $t$: $n_t$, $\lambda_{\parallel,t}$, $\lambda_{\perp,t}$', xy=pt, xytext=(-0.95 * W, 1.12 * W),
                              fontsize=10, arrowprops=dict(arrowstyle='->', color='C3', lw=1.5), color='C3', bbox=dict(fc='white', ec='none', alpha=0.9))
pe = P2(S[F[t0][[1, 2]]].mean(0)); ax.annotate(r'shared edge $e$: hinge, rest angle $\bar\theta_e$', xy=pe, xytext=(-0.95 * W, -1.22 * W),
                                              fontsize=10, arrowprops=dict(arrowstyle='->', color='C2', lw=1.5), color='C2', bbox=dict(fc='white', ec='none', alpha=0.9))
ax.set_xlim(-W, W); ax.set_ylim(-1.32 * W, 1.28 * W)
fig.text(0.02, 0.475, '(d) the discrete model: every triangle is a small piece of nematic sheet of thickness $h$ (blue: programmed directors)', fontsize=11)
# (d, right) one triangle: reference -> rest shape, and a hinge in profile
ax = fig.add_axes([0.63, 0.05, 0.36, 0.40]); ax.set_aspect('equal'); ax.axis('off')
tri = np.array([[0, 0], [1, 0], [0.45, 0.85]]); c0 = tri.mean(0)
n2 = np.array([np.cos(0.5), np.sin(0.5)]); m2 = np.array([-n2[1], n2[0]])
Fm = lpar * np.outer(n2, n2) + lperp * np.outer(m2, m2)
tri2 = (tri - c0) @ Fm.T + c0 + np.array([1.6, 0])
ax.add_patch(Polygon(tri, fc=(0.85, 0.85, 0.85), ec='k')); ax.add_patch(Polygon(tri2, fc=(0.95, 0.85, 0.7), ec='k'))
ax.annotate('', xy=c0 + 0.3 * n2, xytext=c0, arrowprops=dict(arrowstyle='->', color='C3', lw=1.5)); ax.text(*(c0 + 0.36 * n2), r'$n_t$', color='C3')
ax.annotate('', xy=(1.45, 0.4), xytext=(1.05, 0.4), arrowprops=dict(arrowstyle='-|>', lw=1.8))
ax.text(-0.05, -0.25, 'reference (sphere)', fontsize=9); ax.text(1.45, -0.35, r'rest shape $\bar G_t$' + '\n(programmed metric)', fontsize=9)
# hinge profile
hx = np.array([0.4, 1.2]); ax.plot([0.2, 1.0], [-1.0, -1.0], 'k-', lw=2); ax.plot([1.0, 1.75], [-1.0, -0.6], 'k-', lw=2)
ax.plot([1.0, 1.75], [-1.0, -1.0], 'k:', lw=1)
ax.text(1.4, -0.93, r'$\theta_e$', fontsize=11, color='C2'); ax.plot(1.0, -1.0, 'o', color='C2')
ax.text(0.2, -1.3, r'hinge seen along edge $e$: bending energy $\propto k_e(\theta_e-\bar\theta_e)^2$', fontsize=9)
ax.plot([0.2, 1.0], [-0.96, -0.96], color='0.6', lw=0.8); ax.plot([0.2, 1.0], [-1.04, -1.04], color='0.6', lw=0.8)
ax.text(0.22, -0.9, r'thickness $h$', fontsize=8, color='0.4')
ax.set_xlim(-0.2, 3.2); ax.set_ylim(-1.45, 1.1)
fig.savefig(out, dpi=170); print(out)
