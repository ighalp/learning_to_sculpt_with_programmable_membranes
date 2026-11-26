"""Schematic (80-face reference mesh) of particle pointer vectors, barycentric weights and embedding coordinates (Sec. 2.1).

Panels: (A) reference polyhedron inscribed in S^2 with faces f=(a,b,c) and f'=(b,a,d);
(B) central projection of a label u_i onto the flat reference triangle;
(C) current (deformed) membrane with physical positions x_i and the columns of T_f;
(D) local barycentric coordinates of the two faces.
Writes Barycentric_coordinates.png next to the manuscript.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, Arc

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 11})
ROOT = Path(__file__).resolve().parents[2]
OUT = [ROOT / "paper" / "Barycentric_coordinates.png", ROOT / "figures" / "Barycentric_coordinates.png"]

# ---------- icosphere with 320 faces (162 vertices)
def icosphere(levels=2):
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

R, F = icosphere(1)

def rotation_to(src, dst):
    src, dst = src / np.linalg.norm(src), dst / np.linalg.norm(dst)
    v, c = np.cross(src, dst), src @ dst
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)

# chosen face f = (a,b,c), facing the viewer, and its neighbor across edge ab
cent = R[F].mean(1)
f0 = int(np.argmax(cent @ np.array([0.35, -0.45, 0.82])))
a, b, c = F[f0]
f1 = [k for k in range(len(F)) if k != f0 and {a, b} <= set(F[k])][0]
d = [v for v in F[f1] if v not in (a, b)][0]
Rot = rotation_to(cent[f0], np.array([0.18, 0.12, 1.0]))

# deformed (current) membrane: smooth radial bumps plus mild anisotropy
def deform(P):
    x, y, z = P.T
    rad = 1 + 0.10 * (1.5 * z ** 2 - .5) + 0.13 * np.sin(2.3 * x + 1.1 * y) * (0.6 + 0.4 * z)
    Q = P * rad[:, None]
    return Q * np.array([1.0, 1.12, 0.95])
X = deform(R)

# particles: weights (lambda_a, lambda_b, lambda_c) in f; (lambda_b, lambda_a, lambda_d) in f'
W = {1: ((a, b, c), (0.55, 0.15, 0.30)), 2: ((a, b, c), (0.15, 0.25, 0.60)), 3: ((b, a, d), (0.35, 0.40, 0.25))}
PCOL = {1: "#c0392b", 2: "#1f6fb5", 3: "#2e8b57"}
FCOL, FCOL2 = "#f6d7a7", "#cfe8d5"

def proj(P):
    Q = P @ Rot.T
    return Q[..., :2], Q[..., 2]

def draw_mesh(ax, P, highlight=True):
    xy, z = proj(P)
    tri = P[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) @ Rot.T
    front = n[:, 2] > 0
    order = np.argsort(z[F].mean(1))
    for k in order:
        if not front[k]:
            continue
        col = "#f4f1ec"
        if highlight and k == f0: col = FCOL
        if highlight and k == f1: col = FCOL2
        shade = 0.80 + 0.20 * n[k, 2] / np.linalg.norm(n[k])
        rgb = np.array(matplotlib.colors.to_rgb(col)) * shade
        ax.add_patch(Polygon(xy[F[k]], closed=True, fc=np.clip(rgb, 0, 1), ec="#7d7d7d", lw=0.5, zorder=1))
    vis = np.zeros(len(P), bool); vis[F[front].ravel()] = True
    ax.scatter(*xy[vis].T, s=6, c="#404040", zorder=2, lw=0)
    for v in (a, b, c, d):
        ax.scatter(*xy[v], s=26, c="k", zorder=5, lw=0)
    for e in ((a, b), (b, c), (c, a), (a, d), (b, d)):
        ax.plot(*xy[list(e)].T, c="k", lw=1.3, zorder=4)
    ax.set_aspect("equal"); ax.axis("off")
    return xy

def label_vertices(ax, xy, names):
    ctr = xy[[a, b, c, d]].mean(0)
    for v, nm in zip((a, b, c, d), names):
        off = xy[v] - ctr; off = 0.11 * off / np.linalg.norm(off)
        ax.text(*(xy[v] + off), nm, ha="center", va="center", fontsize=12, zorder=6,
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.5))

def particle_points(P):
    pts = {}
    for i, (vs, w) in W.items():
        pts[i] = sum(wi * P[v] for wi, v in zip(w, vs))
    return pts

def zoom(ax, xy, half=0.78):
    ctr = xy[[a, b, c, d]].mean(0)
    ax.set_xlim(ctr[0] - half, ctr[0] + half); ax.set_ylim(ctr[1] - half, ctr[1] + half)

LOFF = {1: (-0.16, 0.03), 2: (-0.15, 0.05), 3: (0.04, -0.10)}
def plabel(ax, q, txt, i, loff=None):
    o = (loff or LOFF)[i]
    ax.text(q[0] + o[0], q[1] + o[1], txt, color=PCOL[i], fontsize=13, zorder=9,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.3))

fig = plt.figure(figsize=(11, 10.2))
gs = fig.add_gridspec(2, 2, wspace=0.14, hspace=0.12)

# ---------- (A) reference polyhedron
ax = fig.add_subplot(gs[0, 0])
xy = draw_mesh(ax, R)
ref_pts = particle_points(R)
for i, p in ref_pts.items():
    u = p / np.linalg.norm(p)
    q, _ = proj(u)
    ax.scatter(*q, s=55, c=PCOL[i], ec="k", lw=0.6, zorder=7)
    plabel(ax, q, rf"$u_{i}$", i)
label_vertices(ax, xy, [r"$r_a$", r"$r_b$", r"$r_c$", r"$r_d$"])
zoom(ax, xy)
def facenames(ax, xy):
    cf = xy[[a, b, c]].mean(0); cg = xy[[a, b, d]].mean(0)
    ax.text(*(0.62 * xy[b] + 0.38 * cf), r"$f$", fontsize=15, color="#8a5a00", ha="center", va="center", zorder=9)
    ax.text(*(0.30 * xy[d] + 0.70 * cg), r"$f'$", fontsize=15, color="#1e6b3a", ha="center", va="center", zorder=9)
facenames(ax, xy)
lo = ax.get_xlim(), ax.get_ylim()
ax.text(lo[0][0] + 0.02, lo[1][0] + 0.04,
        r"vertex labels $a,b,c,d$ at $r_a,\ldots,r_d\in S^2$" "\n" r"faces $f=(a,b,c)$, $f'=(b,a,d)$" "\n"
        r"$u_i\in S^2$: position of particle $i$ on the sphere",
        fontsize=11, color="#333", bbox=dict(fc="white", ec="#bbb", pad=3), zorder=10)
ax.set_title("A   Reference triangulation of $S^2$: vertices $r_v$, pointer vectors $u_i$", loc="left", fontsize=12)

# ---------- (B) central projection, cross-section through O, r_a, r_b
ax = fig.add_subplot(gs[0, 1]); ax.set_aspect("equal"); ax.axis("off")
th_a, th_b, th_u = np.radians(62), np.radians(112), np.radians(80)
pa, pb = np.array([np.cos(th_a), np.sin(th_a)]), np.array([np.cos(th_b), np.sin(th_b)])
ax.add_patch(Arc((0, 0), 2, 2, theta1=35, theta2=145, color="#7d7d7d", lw=1.2, ls="--"))
ax.plot(*np.c_[pa, pb], c="k", lw=2)
ax.plot([0, 1.18 * np.cos(th_a)], [0, 1.18 * np.sin(th_a)], c="#b0b0b0", lw=0.8)
ax.plot([0, 1.18 * np.cos(th_b)], [0, 1.18 * np.sin(th_b)], c="#b0b0b0", lw=0.8)
uu = np.array([np.cos(th_u), np.sin(th_u)])
# intersection of the ray with the chord
s_ = np.linalg.solve(np.c_[uu, pa - pb], pa)
hit = s_[0] * uu
ax.annotate("", xy=1.12 * uu, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=PCOL[1], lw=1.6))
for P_, nm in ((pa, r"$r_a$"), (pb, r"$r_b$")):
    ax.scatter(*P_, s=30, c="k", zorder=5)
    ax.text(*(P_ * 1.12 + np.array([0.07 if P_ is pa else -0.07, -0.02])), nm, ha="center", fontsize=13)
ax.scatter(*uu, s=60, c=PCOL[1], ec="k", lw=0.6, zorder=6)
ax.text(*(uu + np.array([0.05, 0.03])), r"$u_i\in S^2$", fontsize=13, color=PCOL[1])
ax.scatter(*hit, s=45, c="white", ec=PCOL[1], lw=1.6, zorder=6)
ax.annotate(r"$u_i/s_i=\sum_{m\in f}\lambda_{im}\,r_m$", xy=hit, xytext=(hit[0] - 0.98, hit[1] - 0.30),
            fontsize=12, arrowprops=dict(arrowstyle="-", color="#555", lw=0.8))
ax.scatter(0, 0, s=25, c="k"); ax.text(0.03, -0.07, r"$O$", fontsize=13)
ax.text(-0.95, 1.13, "unit sphere $S^2$", color="#666", fontsize=11)
ax.annotate("flat reference\ntriangle", xy=0.3 * hit + 0.7 * pa, xytext=(0.40, 0.30),
            fontsize=11, color="#333", arrowprops=dict(arrowstyle="-", color="#777", lw=0.8))
ax.set_xlim(-1.05, 1.05); ax.set_ylim(-0.15, 1.3)
ax.set_title("B   Ray along $u_i$ crosses the reference face at $u_i/s_i$", loc="left", fontsize=12)

# ---------- (C) current membrane
ax = fig.add_subplot(gs[1, 0])
xy = draw_mesh(ax, X)
cur = particle_points(X)
for i, p in cur.items():
    q, _ = proj(p)
    ax.scatter(*q, s=55, c=PCOL[i], ec="k", lw=0.6, zorder=7)
    plabel(ax, q, rf"$x_{i}$", i, {1: (0.0, -0.13), 2: (0.06, -0.04), 3: (-0.15, 0.03)})
label_vertices(ax, xy, [r"$X_a$", r"$X_b$", r"$X_c$", r"$X_d$"])
for v, nm in ((b, r"$X_b-X_a$"), (c, r"$X_c-X_a$")):
    ax.add_patch(FancyArrowPatch(xy[a], xy[v], arrowstyle="-|>", mutation_scale=14, color="#6a3d9a", lw=2.0,
                                 zorder=6, shrinkA=0, shrinkB=3))
    mid = 0.5 * (xy[a] + xy[v]); nrm = np.array([-(xy[v] - xy[a])[1], (xy[v] - xy[a])[0]])
    nrm = nrm / np.linalg.norm(nrm) * 0.06 * (1 if v == c else -1)
zoom(ax, xy)
facenames(ax, xy)
lo = ax.get_xlim(), ax.get_ylim()
ax.text(lo[0][0] + 0.02, lo[1][0] + 0.04,
        r"Jacobian $T_f=(X_b-X_a,\,X_c-X_a)$ (arrows)" "\n" r"$x_i=\lambda_{ia}X_a+\lambda_{ib}X_b+\lambda_{ic}X_c$",
        fontsize=11, color="#4b2a75", bbox=dict(fc="white", ec="#bbb", pad=3))
ax.set_title(r"C   Current membrane in $\mathbb{R}^3$: positions $X_v$, $x_i$", loc="left", fontsize=12)

# ---------- (D) internal coordinates
ax = fig.add_subplot(gs[1, 1]); ax.set_aspect("equal")
A_, B_, C_ = np.array([0, 0]), np.array([1, 0]), np.array([0, 1])
D_ = np.array([0.72, -0.78])
ax.add_patch(Polygon([A_, B_, C_], fc=FCOL, ec="k", lw=1.3))
ax.add_patch(Polygon([B_, A_, D_], fc=FCOL2, ec="k", lw=1.3, ls="--"))
w1 = W[1][1]; p1 = w1[1] * B_ + w1[2] * C_
tints = {"a": "#e8b4ac", "b": "#f3d9a0", "c": "#b9d3ec"}
for corner, other, key, wv in ((A_, (B_, C_), "a", w1[0]), (B_, (C_, A_), "b", w1[1]), (C_, (A_, B_), "c", w1[2])):
    tri = np.array([p1, *other])
    ax.add_patch(Polygon(tri, fc=tints[key], ec=PCOL[1], lw=0.8, alpha=0.9))
    ctr_ = tri.mean(0) + {"a": (0.04, 0.04), "b": (0.0, 0.0), "c": (0.03, 0.0)}[key]
    ax.text(*ctr_, rf"$\lambda_{{1{key}}}$", ha="center", va="center", fontsize=11.5, zorder=8)
w2 = W[2][1]; p2 = w2[1] * B_ + w2[2] * C_
ax.plot([p2[0], p2[0]], [0, p2[1]], c=PCOL[2], ls=":", lw=1.2)
ax.plot([0, p2[0]], [p2[1], p2[1]], c=PCOL[2], ls=":", lw=1.2)
ax.text(p2[0], 0.012, r"$\lambda_2^1$", color=PCOL[2], ha="center", va="bottom", fontsize=12, zorder=9,
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.2))
ax.text(-0.03, p2[1], r"$\lambda_2^2$", color=PCOL[2], ha="right", va="center", fontsize=12)
w3 = W[3][1]; p3 = w3[0] * B_ + w3[1] * A_ + w3[2] * D_
for P_, i in ((p1, 1), (p2, 2), (p3, 3)):
    ax.scatter(*P_, s=55, c=PCOL[i], ec="k", lw=0.6, zorder=7)
ax.text(p1[0] + 0.03, p1[1] + 0.035, r"$1$", color=PCOL[1], fontsize=12, zorder=8)
ax.text(p2[0] + 0.03, p2[1] + 0.03, r"$2$", color=PCOL[2], fontsize=12, zorder=8)
ax.text(p3[0] + 0.03, p3[1] - 0.07, r"$3$", color=PCOL[3], fontsize=12, zorder=8)
for P_, nm, off in ((A_, "$a$", (-0.06, -0.05)), (B_, "$b$", (0.04, 0.06)), (C_, "$c$", (-0.06, 0.02)), (D_, "$d$", (0.05, -0.03))):
    ax.text(P_[0] + off[0], P_[1] + off[1], nm, fontsize=13, ha="center", va="center")
ax.annotate("", xy=(1.22, 0), xytext=(-0.05, 0), arrowprops=dict(arrowstyle="-|>", color="#555", lw=0.9))
ax.annotate("", xy=(0, 1.2), xytext=(0, -0.05), arrowprops=dict(arrowstyle="-|>", color="#555", lw=0.9))
ax.text(1.24, 0.03, r"$\lambda^1=\lambda_b$", fontsize=12, va="bottom")
ax.text(0.03, 1.21, r"$\lambda^2=\lambda_c$", fontsize=12)
ax.text(0.50, 1.02, "chart of $f$:\n" r"$(\lambda_i^1,\lambda_i^2)=(\lambda_{ib},\lambda_{ic})$", fontsize=11)
ax.text(0.66, 0.50, rf"$(\lambda_{{1a}},\lambda_{{1b}},\lambda_{{1c}})$" "\n" rf"$=({w1[0]:.2f},{w1[1]:.2f},{w1[2]:.2f})$"
        "\n" "= areas opposite $a,b,c$" "\n" "over the face area", fontsize=10.5, color=PCOL[1])
ax.text(1.0, -0.50, "chart of $f'$\n" rf"$(\lambda_{{3b}},\lambda_{{3a}},\lambda_{{3d}})$" "\n" rf"$=({w3[0]:.2f},{w3[1]:.2f},{w3[2]:.2f})$",
        fontsize=10.5, color="#1e6b3a")
ax.set_xlim(-0.2, 1.85); ax.set_ylim(-0.92, 1.3); ax.axis("off")
ax.set_title("D   Internal coordinates: barycentric weights in each face", loc="left", fontsize=12)

for o in OUT:
    o.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(o, dpi=220, bbox_inches="tight", facecolor="white")
print("faces", f0, f1, "vertices a,b,c,d", a, b, c, d)
