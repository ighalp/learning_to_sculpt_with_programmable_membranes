"""Schematic (80-face reference mesh) of a diagonal flip and of one step of the transition law (Sec. 2.4).

Same mesh, faces f=(a,b,c), f'=(b,a,d), particles and colors as barycentric_figure.py (Fig. 1).
Panels: (A) reference sphere with disjoint flip sites and the quadrilateral (a,d,b,c) with diagonal ab;
(B) the same site after the flip (a,b)->(c,d): new faces g=(a,d,c), g'=(d,b,c), unchanged pointer vectors u_i,
new faces and weights from the central projection; (C) current membrane, oblique view: vertices fixed,
physical positions x_i move at fixed u_i on the noncoplanar quadrilateral; (D) one step of the kernel
K = D_e F_{z'} with the two Metropolis factors.
Writes Flip_transition.png next to the manuscript.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 11})
ROOT = Path(__file__).resolve().parents[2]
OUT = [ROOT / "paper" / "Flip_transition.png", ROOT / "figures" / "Flip_transition.png"]


def icosphere(levels=1):
    t = (1 + 5 ** .5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(levels):
        cache, NF = {}, []
        def mid(i, j):
            k = (min(i, j), max(i, j))
            if k not in cache:
                m = V[i] + V[j]; V.append(m / np.linalg.norm(m)); cache[k] = len(V) - 1
            return cache[k]
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            NF += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = NF
    V = np.array(V); F = np.array(F)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = (n * V[F[:, 0]]).sum(1) < 0
    F[flip] = F[flip][:, [0, 2, 1]]
    return V, F


def rotation_to(src, dst):
    src, dst = src / np.linalg.norm(src), dst / np.linalg.norm(dst)
    v, c = np.cross(src, dst), src @ dst
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


R, F0 = icosphere(1)
cent = R[F0].mean(1)
f0 = int(np.argmax(cent @ np.array([0.35, -0.45, 0.82])))
a, b, c = F0[f0]
f1 = [k for k in range(len(F0)) if k != f0 and {a, b} <= set(F0[k])][0]
d = [v for v in F0[f1] if v not in (a, b)][0]
Rot = rotation_to(cent[f0], np.array([0.18, 0.12, 1.0]))

# connectivity after the flip (a,b)->(c,d): the quadrilateral a,d,b,c is split by cd
F1 = F0.copy()
F1[f0] = (a, d, c)
F1[f1] = (d, b, c)


def deform(P):
    x, y, z = P.T
    rad = 1 + 0.10 * (1.5 * z ** 2 - .5) + 0.13 * np.sin(2.3 * x + 1.1 * y) * (0.6 + 0.4 * z)
    Q = P * rad[:, None]
    return Q * np.array([1.0, 1.12, 0.95])


X = deform(R)
X[c] *= 1.30          # lift vertex c so that the quadrilateral a,d,b,c is clearly noncoplanar

# particles: the same weights as in Fig. 1
W = {1: ((a, b, c), (0.55, 0.15, 0.30)), 2: ((a, b, c), (0.15, 0.25, 0.60)), 3: ((b, a, d), (0.35, 0.40, 0.25))}
PCOL = {1: "#c0392b", 2: "#1f6fb5", 3: "#2e8b57"}
FCOL, FCOL2 = "#f6d7a7", "#cfe8d5"        # f, f'  (as in Fig. 1)
GCOL, GCOL2 = "#d5e3f5", "#e6d6ef"        # g, g'  (after the flip)
SITE = "#e6d9b8"

U = {}
for i, (vs, w) in W.items():
    p = sum(wi * R[v] for wi, v in zip(w, vs)); U[i] = p / np.linalg.norm(p)


loc_old = {i: (tuple(W[i][0]), np.array(W[i][1])) for i in W}
loc_new = {}
for i in W:
    for k in (f0, f1):
        vs = F1[k]
        lam = np.linalg.solve(R[vs].T, U[i]); lam = lam / lam.sum()
        if (lam >= -1e-12).all():
            loc_new[i] = (tuple(vs), lam); break


def phys(P, loc):
    vs, lam = loc
    return sum(l * P[v] for l, v in zip(lam, vs))


# disjoint flip sites (pairs of faces sharing an edge), greedy, starting with the chosen one
def flip_sites():
    used = {f0, f1}; sites = [(f0, f1)]
    edges = {}
    for k, t in enumerate(F0):
        for j in range(3):
            e = tuple(sorted((t[j], t[(j + 1) % 3])))
            edges.setdefault(e, []).append(k)
    rng = np.random.default_rng(3)
    keys = list(edges); rng.shuffle(keys)
    for e in keys:
        k1, k2 = edges[e]
        if k1 in used or k2 in used:
            continue
        # avoid sites that touch the chosen quadrilateral, so it stays visually isolated
        if set(F0[k1]) & {a, b, c, d} or set(F0[k2]) & {a, b, c, d}:
            continue
        used |= {k1, k2}; sites.append((k1, k2))
    return sites


SITES = flip_sites()


def proj(P, Rm):
    Q = P @ Rm.T
    return Q[..., :2], Q[..., 2]


def draw_mesh(ax, P, F, Rm, colors, bold_edges, dashed_edges=(), site_faces=()):
    xy, z = proj(P, Rm)
    tri = P[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) @ Rm.T
    front = n[:, 2] > 0
    order = np.argsort(z[F].mean(1))
    for k in order:
        if not front[k]:
            continue
        col = colors.get(k, SITE if k in site_faces else "#f4f1ec")
        shade = 0.80 + 0.20 * n[k, 2] / np.linalg.norm(n[k])
        rgb = np.array(matplotlib.colors.to_rgb(col)) * shade
        ax.add_patch(Polygon(xy[F[k]], closed=True, fc=np.clip(rgb, 0, 1), ec="#7d7d7d", lw=0.5, zorder=1))
    vis = np.zeros(len(P), bool); vis[F[front].ravel()] = True
    ax.scatter(*xy[vis].T, s=6, c="#404040", zorder=2, lw=0)
    for v in (a, b, c, d):
        ax.scatter(*xy[v], s=26, c="k", zorder=5, lw=0)
    for e in bold_edges:
        ax.plot(*xy[list(e)].T, c="k", lw=1.3, zorder=4)
    for e in dashed_edges:
        ax.plot(*xy[list(e)].T, c="#777", lw=1.3, ls=(0, (4, 3)), zorder=4)
    ax.set_aspect("equal"); ax.axis("off")
    return xy


def label_vertices(ax, xy, names, scale=0.11):
    ctr = xy[[a, b, c, d]].mean(0)
    for v, nm in zip((a, b, c, d), names):
        off = xy[v] - ctr; off = scale * off / np.linalg.norm(off)
        ax.text(*(xy[v] + off), nm, ha="center", va="center", fontsize=12, zorder=6,
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.5))


def zoom(ax, xy, half=0.78):
    ctr = xy[[a, b, c, d]].mean(0)
    ax.set_xlim(ctr[0] - half, ctr[0] + half); ax.set_ylim(ctr[1] - half, ctr[1] + half)


def plabel(ax, q, txt, i, off):
    ax.text(q[0] + off[0], q[1] + off[1], txt, color=PCOL[i], fontsize=13, zorder=9,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.3))


def keybox(ax, text, color="#333"):
    lo = ax.get_xlim(), ax.get_ylim()
    ax.text(lo[0][0] + 0.02, lo[1][0] + 0.04, text, fontsize=11, color=color,
            bbox=dict(fc="white", ec="#bbb", pad=3), zorder=10)


QUAD_OUT = ((a, d), (d, b), (b, c), (c, a))
site_faces = {k for s in SITES[1:] for k in s}

RED, BLUE = "#c0392b", "#1f4f8a"
fig = plt.figure(figsize=(11, 13.6))
gs = fig.add_gridspec(3, 2, height_ratios=[0.50, 1.0, 0.36], wspace=0.10, hspace=0.06)

# ---------- (A) the edge flip itself: one quadrilateral before and after
ax = fig.add_subplot(gs[0, :]); ax.set_aspect("equal"); ax.axis("off")
q2, _ = proj(R, Rot)
Q = {v: q2[v] for v in (a, b, c, d)}
ctr = np.mean([Q[v] for v in (a, b, c, d)], axis=0)
Q = {v: (Q[v] - ctr) * 1.55 for v in Q}
uq = {i: (proj(U[i], Rot)[0] - ctr) * 1.55 for i in W}
shift = {"L": np.array([-1.45, 0.0]), "R": np.array([1.45, 0.0])}
names = {a: "a", b: "b", c: "c", d: "d"}


FACE_POS = {r"$f$": 0.25 * Q[a] + 0.25 * Q[b] + 0.50 * Q[c] + np.array([0.05, -0.12]),
            r"$f'$": 0.20 * Q[a] + 0.20 * Q[b] + 0.60 * Q[d] + np.array([0.05, 0.02]),
            r"$g$": 0.40 * Q[a] + 0.40 * Q[d] + 0.20 * Q[c] + np.array([-0.07, -0.02]),
            r"$g'$": 0.40 * Q[b] + 0.25 * Q[d] + 0.35 * Q[c] + np.array([0.10, -0.02])}


def quad(side, faces, cols, fnames, diag, diagcol, ghost=None):
    s_ = shift[side]
    for (vs, col, nm, w) in zip(faces, cols, fnames, ((0.33, 0.33, 0.34),) * 2):
        P = np.array([Q[v] + s_ for v in vs])
        ax.add_patch(Polygon(P, fc=col, ec="none", zorder=1))
        ctr_ = FACE_POS[nm[0]] + s_
        ax.text(*ctr_, nm[0], fontsize=16, color=nm[1], ha="center", va="center", zorder=6)
    for e in ((a, d), (d, b), (b, c), (c, a)):
        ax.plot(*np.array([Q[e[0]] + s_, Q[e[1]] + s_]).T, c="k", lw=1.4, zorder=3)
    if ghost:
        ax.plot(*np.array([Q[ghost[0]] + s_, Q[ghost[1]] + s_]).T, c=RED, lw=1.6, ls=(0, (4, 3)), zorder=3, alpha=0.8)
    ax.plot(*np.array([Q[diag[0]] + s_, Q[diag[1]] + s_]).T, c=diagcol, lw=3.2, zorder=4)
    for v in (a, b, c, d):
        ax.scatter(*(Q[v] + s_), s=34, c="k", zorder=5)
        off = Q[v] / np.linalg.norm(Q[v]) * 0.13
        ax.text(*(Q[v] + s_ + off), f"${names[v]}$", fontsize=14, ha="center", va="center")
    for i in W:
        ax.scatter(*(uq[i] + s_), s=55, c=PCOL[i], ec="k", lw=0.6, zorder=7)
        ax.text(*(uq[i] + s_ + np.array([0.05, 0.04])), rf"$u_{i}$", fontsize=12.5, color=PCOL[i], zorder=8,
                bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.2))


quad("L", [(a, b, c), (b, a, d)], [FCOL, FCOL2], [(r"$f$", "#8a5a00"), (r"$f'$", "#1e6b3a")], (a, b), RED)
quad("R", [(a, d, c), (d, b, c)], [GCOL, GCOL2], [(r"$g$", BLUE), (r"$g'$", "#5b2d7a")], (c, d), BLUE, ghost=(a, b))
ax.add_patch(FancyArrowPatch((-0.55, 0.05), (0.55, 0.05), arrowstyle="-|>", mutation_scale=22,
                             connectionstyle="arc3,rad=-0.35", color="#444", lw=1.8))
ax.text(0, 0.42, r"flip $(a,b)\to(c,d)$", fontsize=14, ha="center")
ax.text(0, -0.30, "remove edge $ab$,\ninsert edge $cd$;\nvertices and pointer\nvectors $u_i$ unchanged",
        fontsize=11, ha="center", va="top", color="#333")
ax.text(-1.45, -0.90, r"links $e$:  $f=(a,b,c)$, $f'=(b,a,d)$", fontsize=12, ha="center")
ax.text(1.45, -0.90, r"links $e'$:  $g=(a,d,c)$, $g'=(d,b,c)$", fontsize=12, ha="center")
ax.set_xlim(-2.45, 2.45); ax.set_ylim(-0.98, 0.78)
ax.set_title(r"A   Edge flip on one quadrilateral of the reference triangulation", loc="left", fontsize=12)

# ---------- (B) reference sphere after the flip, with the other allowed sites
ax = fig.add_subplot(gs[1, 0])
xy = draw_mesh(ax, R, F1, Rot, {f0: GCOL, f1: GCOL2}, QUAD_OUT, site_faces=site_faces)
ax.plot(*xy[[a, b]].T, c=RED, lw=1.6, ls=(0, (4, 3)), zorder=4)
ax.plot(*xy[[c, d]].T, c=BLUE, lw=3.0, zorder=4)
gname = {tuple(F1[f0]): "g", tuple(F1[f1]): "g'"}
for i in W:
    q, _ = proj(U[i], Rot)
    ax.scatter(*q, s=55, c=PCOL[i], ec="k", lw=0.6, zorder=7)
    plabel(ax, q, rf"$u_{i}$", i, {1: (-0.17, 0.02), 2: (0.03, 0.04), 3: (0.04, -0.10)}[i])
label_vertices(ax, xy, [r"$r_a$", r"$r_b$", r"$r_c$", r"$r_d$"])
zoom(ax, xy, half=0.80); yl = ax.get_ylim(); ax.set_ylim(yl[0] - 0.30, yl[1] - 0.30)
lines = [r"new faces and weights from Eq. (1):"]
for i in W:
    vs, lam = loc_new[i]
    vn = "".join(names[v] for v in vs)
    lines.append(rf"$u_{i}\in {gname[vs]}$:  $(\lambda_{{{i}{vn[0]}}},\lambda_{{{i}{vn[1]}}},\lambda_{{{i}{vn[2]}}})=({lam[0]:.2f},{lam[1]:.2f},{lam[2]:.2f})$")
lines.append("tan pairs: other allowed flip sites")
keybox(ax, "\n".join(lines))
ax.set_title(r"B   Reference sphere after the flip", loc="left", fontsize=12)

# ---------- (C) current membrane, oblique view
ax = fig.add_subplot(gs[1, 1])
th = np.radians(-52)
tilt = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
Rc = tilt @ Rot
xy = draw_mesh(ax, X, F1, Rc, {f0: GCOL, f1: GCOL2}, QUAD_OUT)
ax.plot(*xy[[a, b]].T, c=RED, lw=1.6, ls=(0, (4, 3)), zorder=4)
ax.plot(*xy[[c, d]].T, c=BLUE, lw=3.0, zorder=4)
for i in W:
    po, _ = proj(phys(X, loc_old[i]), Rc)
    pn, _ = proj(phys(X, loc_new[i]), Rc)
    ax.scatter(*po, s=55, facecolors="white", edgecolors=PCOL[i], lw=1.6, zorder=7)
    ax.scatter(*pn, s=55, c=PCOL[i], ec="k", lw=0.6, zorder=8)
    ax.add_patch(FancyArrowPatch(po, pn, arrowstyle="-|>", mutation_scale=11, color=PCOL[i], lw=1.4,
                                 zorder=7, shrinkA=4, shrinkB=4))
    plabel(ax, pn, rf"$x_{i}$", i, {1: (0.03, 0.03), 2: (0.04, 0.02), 3: (0.04, -0.07)}[i])
label_vertices(ax, xy, [r"$X_a$", r"$X_b$", r"$X_c$", r"$X_d$"], scale=0.10)
zoom(ax, xy, half=0.72); yl = ax.get_ylim(); ax.set_ylim(yl[0] - 0.02, yl[1] - 0.02)
keybox(ax, r"$X_v$ fixed; open: $x_i$ on $f,f'$; filled: $x_i$ on $g,g'$")
ax.set_title(r"C   Current membrane: $x_i$ jumps at fixed $u_i$", loc="left", fontsize=12)

# ---------- (D) one step of the transition law, left to right
ax = fig.add_subplot(gs[2, :]); ax.set_xlim(0, 1); ax.set_ylim(-0.22, 1.04); ax.axis("off")


def box(x, y, w, h, txt, fc="#f7f7f7", ec="#555", fs=11):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008", fc=fc, ec=ec, lw=1.1))
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs)


def arr(p, q, col="#444"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=col, lw=1.2))


Y = 0.58
box(0.055, Y, 0.09, 0.22, r"$(z,e)$")
arr((0.10, Y), (0.185, Y)); ax.text(0.1425, Y + 0.17, r"$\mathcal{D}_e(z,\mathrm{d}z')$", ha="center", fontsize=11)
ax.text(0.1425, Y - 0.20, "Langevin step,\nlinks fixed", ha="center", va="top", fontsize=9.5, color="#444")
box(0.23, Y, 0.09, 0.22, r"$(z',e)$")
ax.add_patch(FancyBboxPatch((0.29, 0.06), 0.565, 0.94, boxstyle="round,pad=0.005", fc="none", ec="#999", ls="--", lw=1))
ax.text(0.295, 0.93, "each of 8 sites drawn from the 80", fontsize=9.5, color="#666", va="center")
arr((0.275, Y), (0.32, Y))
box(0.395, Y, 0.14, 0.36, "admissible?\nnew edge absent,\ngeometry valid", fc="#fbfbfb", fs=10)
arr((0.465, Y), (0.495, Y))
box(0.585, Y, 0.17, 0.36, r"$\min\{1,\frac{w_{e'}}{w_e}e^{-\Delta E_s/\Theta}\}$" "\nmembrane test", fc="#f3ece0", fs=10.5)
arr((0.67, Y), (0.70, Y))
box(0.77, Y, 0.13, 0.36, r"$\min\{1,e^{-\Delta E_{\rm mat}/\Theta}\}$" "\nparticle test", fc="#e7f0e9", fs=10.5)
arr((0.835, Y), (0.885, Y)); ax.text(0.865, Y + 0.07, "accept", ha="center", fontsize=9, color=BLUE)
box(0.945, Y, 0.10, 0.22, r"$(z',e')$", fc="#e1ebf7")
for x in (0.395, 0.585, 0.77):
    ax.plot([x, x], [Y - 0.18, 0.24], c="#a33", lw=1.1)
    ax.text(x + 0.008, 0.29, "no" if x < 0.4 else "reject", fontsize=9.5, color="#a33")
ax.plot([0.395, 0.77], [0.24, 0.24], c="#a33", lw=1.1)
box(0.66, 0.15, 0.25, 0.13, r"retain $e$ at this site", fc="#f6e3e3", ec="#a33", fs=10)
ax.text(0.945, 0.30, r"$e'\sim\mathcal{F}_{z'}(e,\cdot)$", ha="center", fontsize=11)
ax.text(0.5, -0.13, r"one step:  $K((z,e),\mathrm{d}z',e')=\mathcal{D}_e(z,\mathrm{d}z')\,\mathcal{F}_{z'}(e,e')$", fontsize=12.5, ha="center")
ax.set_title("D   One step of the transition law", loc="left", fontsize=12)

for o in OUT:
    o.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(o, dpi=220, bbox_inches="tight", facecolor="white")
print("faces", f0, f1, "vertices a,b,c,d", a, b, c, d)
for i in W:
    print(i, "old", loc_old[i][0], np.round(loc_old[i][1], 3), "new", loc_new[i][0], np.round(loc_new[i][1], 3),
          "|dx|", round(float(np.linalg.norm(phys(X, loc_new[i]) - phys(X, loc_old[i]))), 4))
print("flip sites shown", len(SITES))
