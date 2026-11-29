// Self-contact of the shell: smooth barrier on the distance between non-incident primitives (incremental
// potential contact, Li et al. 2020):
//     b(d) = -kappa (d - dhat)^2 ln(d / dhat)  for d < dhat,  0 otherwise,
// summed over vertex-triangle pairs (vertex not in the triangle) and edge-edge pairs (no shared vertex).
// It diverges as d -> 0 (surfaces cannot pass through each other along a continuous path) and vanishes with its
// first two derivatives at d = dhat. Distances: case analysis at the value level (point-plane, point-segment,
// point-point; segment-segment interior, or the four point-segment cases), then the squared-distance formula of the
// active case evaluated in hyper-dual numbers, which gives the exact gradient and Hessian of each pair term.
// Candidates: uniform grid of cell size h_cell over vertices, triangle and edge bounding boxes inflated by dhat.
// Pairs whose vertices lie within k rings of each other on the surface (exclusion lists exptr/exidx, sorted) do not
// feel the thickness-range barrier; when per-vertex ranges rv are given, such near pairs (not sharing a vertex) feel
// the same barrier with the shorter range min(rv) over their vertices (half the smallest gap of those vertices in
// the target and the sphere, so it vanishes in both states), which keeps the sheet from folding through itself.
// vmin (optional) receives, per vertex, the smallest distance of any candidate pair containing it.
// hebb_eval: Hebbian face-pair interaction  U = c (xi_s . xi_t) phi(|c_s - c_t|),  phi(d) = (1 - d^2/rc^2)^2 for d < rc,
// c_s the face centroids, same exclusion; exact gradient and Hessian (18 x 18 per pair).
#include <cmath>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cstdint>

struct HD { double v, a, b, ab; };
static inline HD mk(double v) { return {v, 0, 0, 0}; }
static inline HD operator+(HD x, HD y) { return {x.v + y.v, x.a + y.a, x.b + y.b, x.ab + y.ab}; }
static inline HD operator-(HD x, HD y) { return {x.v - y.v, x.a - y.a, x.b - y.b, x.ab - y.ab}; }
static inline HD operator*(HD x, HD y) { return {x.v * y.v, x.a * y.v + x.v * y.a, x.b * y.v + x.v * y.b, x.ab * y.v + x.a * y.b + x.b * y.a + x.v * y.ab}; }
static inline HD operator*(double s, HD x) { return {s * x.v, s * x.a, s * x.b, s * x.ab}; }
static inline HD fn(HD x, double f, double f1, double f2) { return {f, f1 * x.a, f1 * x.b, f1 * x.ab + f2 * x.a * x.b}; }
static inline HD inv(HD x) { double v = 1 / x.v; return fn(x, v, -v * v, 2 * v * v * v); }
static inline HD operator/(HD x, HD y) { return x * inv(y); }
static inline HD hsqrt(HD x) { double r = std::sqrt(x.v); return fn(x, r, 0.5 / r, -0.25 / (r * x.v)); }
static inline HD hlog(HD x) { return fn(x, std::log(x.v), 1 / x.v, -1 / (x.v * x.v)); }

struct P3 { HD x, y, z; };
static inline P3 sub(P3 a, P3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline HD dot(P3 a, P3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline P3 cross(P3 a, P3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

// value-level helpers
static inline void vsub(const double* a, const double* b, double* o) { o[0] = a[0] - b[0]; o[1] = a[1] - b[1]; o[2] = a[2] - b[2]; }
static inline double vdot(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static inline void vcross(const double* a, const double* b, double* o) { o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0]; }

// cases. type codes: 0 point-point(p, a), 1 point-line(p, a, b), 2 point-plane(p, a, b, c), 3 line-line(a, b, c, d)
struct Case { int type; int idx[4]; };   // idx: local indices into the 4 points of the pair

static double pp2(const double* p, const double* a) { double d[3]; vsub(p, a, d); return vdot(d, d); }
static void point_seg(const double* p, const double* a, const double* b, int ip, int ia, int ib, Case& c, double& d2) {
    double e[3], w[3]; vsub(b, a, e); vsub(p, a, w);
    double t = vdot(w, e) / vdot(e, e);
    if (t <= 0) { c = {0, {ip, ia, -1, -1}}; d2 = pp2(p, a); }
    else if (t >= 1) { c = {0, {ip, ib, -1, -1}}; d2 = pp2(p, b); }
    else { double cr[3]; vcross(w, e, cr); c = {1, {ip, ia, ib, -1}}; d2 = vdot(cr, cr) / vdot(e, e); }
}
// pts: 4 points (point-triangle: p, a, b, c ; edge-edge: a0, a1, b0, b1)
static double classify_pt(const double* const* q, Case& c) {
    const double *p = q[0], *a = q[1], *b = q[2], *cc = q[3];
    double e0[3], e1[3], n[3], w[3]; vsub(b, a, e0); vsub(cc, a, e1); vcross(e0, e1, n); vsub(p, a, w);
    double nn = vdot(n, n);
    // barycentric coordinates of the projection
    double d00 = vdot(e0, e0), d01 = vdot(e0, e1), d11 = vdot(e1, e1), d20 = vdot(w, e0), d21 = vdot(w, e1);
    double den = d00 * d11 - d01 * d01, v = (d11 * d20 - d01 * d21) / den, u = (d00 * d21 - d01 * d20) / den;
    if (v >= 0 && u >= 0 && v + u <= 1) { c = {2, {0, 1, 2, 3}}; double s = vdot(w, n); return s * s / nn; }
    double best = INFINITY; Case cb{}; double d2; Case ct;
    point_seg(p, a, b, 0, 1, 2, ct, d2); if (d2 < best) { best = d2; cb = ct; }
    point_seg(p, b, cc, 0, 2, 3, ct, d2); if (d2 < best) { best = d2; cb = ct; }
    point_seg(p, cc, a, 0, 3, 1, ct, d2); if (d2 < best) { best = d2; cb = ct; }
    c = cb; return best;
}
static double classify_ee(const double* const* q, Case& c) {
    const double *a0 = q[0], *a1 = q[1], *b0 = q[2], *b1 = q[3];
    double u[3], v[3], w[3], n[3]; vsub(a1, a0, u); vsub(b1, b0, v); vsub(a0, b0, w); vcross(u, v, n);
    double A = vdot(u, u), B = vdot(u, v), C = vdot(v, v), D = vdot(u, w), E = vdot(v, w), den = A * C - B * B;
    if (vdot(n, n) > 1e-8 * A * C) {
        double s = (B * E - C * D) / den, t = (A * E - B * D) / den;
        if (s > 0 && s < 1 && t > 0 && t < 1) { c = {3, {0, 1, 2, 3}}; double r = vdot(w, n); return r * r / vdot(n, n); }
    }
    double best = INFINITY; Case cb{}; double d2; Case ct;
    point_seg(a0, b0, b1, 0, 2, 3, ct, d2); if (d2 < best) { best = d2; cb = ct; }
    point_seg(a1, b0, b1, 1, 2, 3, ct, d2); if (d2 < best) { best = d2; cb = ct; }
    point_seg(b0, a0, a1, 2, 0, 1, ct, d2); if (d2 < best) { best = d2; cb = ct; }
    point_seg(b1, a0, a1, 3, 0, 1, ct, d2); if (d2 < best) { best = d2; cb = ct; }
    c = cb; return best;
}
static HD dist2(const Case& c, const P3* P) {
    if (c.type == 0) { P3 d = sub(P[c.idx[0]], P[c.idx[1]]); return dot(d, d); }
    if (c.type == 1) { P3 e = sub(P[c.idx[2]], P[c.idx[1]]), w = sub(P[c.idx[0]], P[c.idx[1]]); P3 cr = cross(w, e); return dot(cr, cr) / dot(e, e); }
    if (c.type == 2) { P3 n = cross(sub(P[2], P[1]), sub(P[3], P[1])); HD s = dot(sub(P[0], P[1]), n); return s * s / dot(n, n); }
    P3 n = cross(sub(P[1], P[0]), sub(P[3], P[2])); HD s = dot(sub(P[0], P[2]), n); return s * s / dot(n, n);
}
static HD barrier(HD s, double dhat, double kappa) {   // s = d^2
    HD d = hsqrt(s); HD g = d - mk(dhat);
    return (-kappa) * (g * g) * hlog(d * mk(1 / dhat));
}

struct Grid {
    double h; std::unordered_map<int64_t, std::vector<int>> cells;
    int64_t key(int i, int j, int k) const { return ((int64_t)(i + 1048576) << 42) | ((int64_t)(j + 1048576) << 21) | (int64_t)(k + 1048576); }
    void insert(const double* lo, const double* hi, int id) {
        int a0 = (int)std::floor(lo[0] / h), a1 = (int)std::floor(hi[0] / h), b0 = (int)std::floor(lo[1] / h), b1 = (int)std::floor(hi[1] / h), c0 = (int)std::floor(lo[2] / h), c1 = (int)std::floor(hi[2] / h);
        for (int i = a0; i <= a1; i++) for (int j = b0; j <= b1; j++) for (int k = c0; k <= c1; k++) cells[key(i, j, k)].push_back(id);
    }
};

static int g_cap_far = 0;   // 1: distant pairs use min(dhat, local ranges) as well (steric range capped by the target gaps)
static inline bool excluded(const long* exptr, const int* exidx, int u, int w) {
    if (!exptr) return false;
    return std::binary_search(exidx + exptr[u], exidx + exptr[u + 1], w);
}
static inline bool excl_sets(const long* exptr, const int* exidx, const int* A, int na, const int* B, int nb) {
    for (int i = 0; i < na; i++) for (int j = 0; j < nb; j++) if (A[i] == B[j] || excluded(exptr, exidx, A[i], B[j])) return true;
    return false;
}

extern "C" {
void set_cap_far(int c) { g_cap_far = c; }
// Returns the contact energy; fills grad (3 nv, added) when non-null; when hess_cap > 0 writes up to hess_cap
// triplets (rows, cols, vals; per pair 144, projected to PSD by the caller in Python is too slow, so the pair
// Hessian is written unprojected and flagged) and the count into *nhess. dmin returns the smallest distance found
// (inf when no candidate within dhat). npairs: number of active pairs.
double contact_eval(int nv, const double* X, int nf, const int* F, int ne, const int* Ed, double dhat, double kappa,
                    double* grad, long hess_cap, long* rows, long* cols, double* vals, long* nhess, double* dmin, int* npairs,
                    const long* exptr, const int* exidx, const double* rv, double* vmin) {
    double h = 0;
    for (int e = 0; e < ne; e++) { const double *a = X + 3 * Ed[2 * e], *b = X + 3 * Ed[2 * e + 1]; h = std::max(h, std::sqrt(pp2(a, b))); }
    h = std::max(h, 4 * dhat);
    Grid gt{h}, ge{h};
    for (int t = 0; t < nf; t++) {
        double lo[3], hi[3];
        for (int d = 0; d < 3; d++) { lo[d] = std::min({X[3 * F[3 * t] + d], X[3 * F[3 * t + 1] + d], X[3 * F[3 * t + 2] + d]}) - dhat; hi[d] = std::max({X[3 * F[3 * t] + d], X[3 * F[3 * t + 1] + d], X[3 * F[3 * t + 2] + d]}) + dhat; }
        gt.insert(lo, hi, t);
    }
    for (int e = 0; e < ne; e++) {
        double lo[3], hi[3];
        for (int d = 0; d < 3; d++) { lo[d] = std::min(X[3 * Ed[2 * e] + d], X[3 * Ed[2 * e + 1] + d]) - dhat; hi[d] = std::max(X[3 * Ed[2 * e] + d], X[3 * Ed[2 * e + 1] + d]) + dhat; }
        ge.insert(lo, hi, e);
    }
    double E = 0, dm = INFINITY; long nh = 0; int np = 0;
    auto handle = [&](int* vid, bool pt, double range) {
        const double* q[4] = {X + 3 * vid[0], X + 3 * vid[1], X + 3 * vid[2], X + 3 * vid[3]};
        Case c; double d2 = pt ? classify_pt(q, c) : classify_ee(q, c);
        double d = std::sqrt(d2); dm = std::min(dm, d);
        if (vmin) for (int m = 0; m < 4; m++) vmin[vid[m]] = std::min(vmin[vid[m]], d);
        if (d >= range) return;
        double dhat = range;
        np++;
        P3 P[4];
        for (int m = 0; m < 4; m++) P[m] = {mk(q[m][0]), mk(q[m][1]), mk(q[m][2])};
        auto comp = [&](P3& p, int k) -> HD& { return k == 0 ? p.x : (k == 1 ? p.y : p.z); };
        double g[12], H[144];
        for (int i = 0; i < 12; i++) for (int j = i; j < 12; j++) {
            comp(P[i / 3], i % 3).a = 1; comp(P[j / 3], j % 3).b = 1;
            HD b = barrier(dist2(c, P), dhat, kappa);
            comp(P[i / 3], i % 3).a = 0; comp(P[j / 3], j % 3).b = 0;
            H[i * 12 + j] = H[j * 12 + i] = b.ab;
            if (i == j) g[i] = b.a;
            if (i == 0 && j == 0) E += b.v;
        }
        if (grad) for (int m = 0; m < 4; m++) for (int k = 0; k < 3; k++) grad[3 * vid[m] + k] += g[3 * m + k];
        if (hess_cap > 0 && nh + 144 <= hess_cap)
            for (int i = 0; i < 12; i++) for (int j = 0; j < 12; j++) { rows[nh] = 3 * vid[i / 3] + i % 3; cols[nh] = 3 * vid[j / 3] + j % 3; vals[nh] = H[i * 12 + j]; nh++; }
    };
    // vertex-triangle
    for (int v = 0; v < nv; v++) {
        const double* p = X + 3 * v;
        auto it = gt.cells.find(gt.key((int)std::floor(p[0] / h), (int)std::floor(p[1] / h), (int)std::floor(p[2] / h)));
        if (it == gt.cells.end()) continue;
        for (int t : it->second) {
            const int* f = F + 3 * t; if (f[0] == v || f[1] == v || f[2] == v) continue;
            double range = dhat;
            if (g_cap_far && rv) range = std::min({dhat, rv[v], rv[f[0]], rv[f[1]], rv[f[2]]});
            if (excl_sets(exptr, exidx, &v, 1, f, 3)) {
                if (!rv && !vmin) continue;
                range = rv ? std::min({rv[v], rv[f[0]], rv[f[1]], rv[f[2]]}) : 0.0;
            }
            bool in = true;
            for (int d = 0; d < 3 && in; d++) {
                double lo = std::min({X[3 * f[0] + d], X[3 * f[1] + d], X[3 * f[2] + d]}) - dhat, hi = std::max({X[3 * f[0] + d], X[3 * f[1] + d], X[3 * f[2] + d]}) + dhat;
                in = p[d] >= lo && p[d] <= hi;
            }
            if (!in) continue;
            int vid[4] = {v, f[0], f[1], f[2]}; handle(vid, true, range);
        }
    }
    // edge-edge (each unordered pair once: e < e2), candidates from the cells of the edge's own box
    std::vector<int> mark(ne, -1);
    for (int e = 0; e < ne; e++) {
        int a = Ed[2 * e], b = Ed[2 * e + 1];
        double lo[3], hi[3];
        for (int d = 0; d < 3; d++) { lo[d] = std::min(X[3 * a + d], X[3 * b + d]) - dhat; hi[d] = std::max(X[3 * a + d], X[3 * b + d]) + dhat; }
        int a0 = (int)std::floor(lo[0] / h), a1 = (int)std::floor(hi[0] / h), b0 = (int)std::floor(lo[1] / h), b1 = (int)std::floor(hi[1] / h), c0 = (int)std::floor(lo[2] / h), c1 = (int)std::floor(hi[2] / h);
        for (int i = a0; i <= a1; i++) for (int j = b0; j <= b1; j++) for (int k = c0; k <= c1; k++) {
            auto it = ge.cells.find(ge.key(i, j, k)); if (it == ge.cells.end()) continue;
            for (int e2 : it->second) {
                if (e2 <= e || mark[e2] == e) continue; mark[e2] = e;
                int c_ = Ed[2 * e2], d_ = Ed[2 * e2 + 1];
                if (c_ == a || c_ == b || d_ == a || d_ == b) continue;
                double range = dhat;
                if (g_cap_far && rv) range = std::min({dhat, rv[a], rv[b], rv[c_], rv[d_]});
                { int A2[2] = {a, b}, B2[2] = {c_, d_};
                  if (excl_sets(exptr, exidx, A2, 2, B2, 2)) { if (!rv && !vmin) continue; range = rv ? std::min({rv[a], rv[b], rv[c_], rv[d_]}) : 0.0; } }
                bool in = true;
                for (int d = 0; d < 3 && in; d++) {
                    double lo2 = std::min(X[3 * c_ + d], X[3 * d_ + d]), hi2 = std::max(X[3 * c_ + d], X[3 * d_ + d]);
                    in = hi2 >= lo[d] && lo2 <= hi[d];
                }
                if (!in) continue;
                int vid[4] = {a, b, c_, d_}; handle(vid, false, range);
            }
        }
    }
    if (nhess) *nhess = nh; if (dmin) *dmin = dm; if (npairs) *npairs = np;
    return E;
}

// Hebbian face pairs. xi: nf x P charges (row-major), coef c. If pairs_out is non-null (capacity pcap) the active
// pairs (s, t) are listed (for the inverse design) and nothing else is computed.
double hebb_eval(int nv, const double* X, int nf, const int* F, int P, const double* xi, double coef, double rc,
                 const long* exptr, const int* exidx, double* grad, long hess_cap, long* rows, long* cols, double* vals,
                 long* nhess, int* pairs_out, long pcap, long* npairs) {
    std::vector<double> C(3 * (size_t)nf);
    for (int t = 0; t < nf; t++) for (int d = 0; d < 3; d++) C[3 * t + d] = (X[3 * F[3 * t] + d] + X[3 * F[3 * t + 1] + d] + X[3 * F[3 * t + 2] + d]) / 3;
    double h = rc; Grid g{h};
    for (int t = 0; t < nf; t++) { double lo[3] = {C[3 * t], C[3 * t + 1], C[3 * t + 2]}; g.insert(lo, lo, t); }
    double E = 0; long nh = 0, np = 0; double rc2 = rc * rc;
    for (int s = 0; s < nf; s++) {
        int ci = (int)std::floor(C[3 * s] / h), cj = (int)std::floor(C[3 * s + 1] / h), ck = (int)std::floor(C[3 * s + 2] / h);
        for (int i = ci - 1; i <= ci + 1; i++) for (int j = cj - 1; j <= cj + 1; j++) for (int k = ck - 1; k <= ck + 1; k++) {
            auto it = g.cells.find(g.key(i, j, k)); if (it == g.cells.end()) continue;
            for (int t : it->second) {
                if (t <= s) continue;
                double D[3] = {C[3 * s] - C[3 * t], C[3 * s + 1] - C[3 * t + 1], C[3 * s + 2] - C[3 * t + 2]};
                double d2 = vdot(D, D); if (d2 >= rc2) continue;
                if (excl_sets(exptr, exidx, F + 3 * s, 3, F + 3 * t, 3)) continue;
                if (pairs_out) { if (np < pcap) { pairs_out[2 * np] = s; pairs_out[2 * np + 1] = t; } np++; continue; }
                np++;
                double J = 0; for (int p = 0; p < P; p++) J += xi[P * s + p] * xi[P * t + p]; J *= coef;
                double q = 1 - d2 / rc2; E += J * q * q;
                // dphi/dD = -4 q D / rc2 ; d2phi/dD2 = -4 q I / rc2 + 8 D D^T / rc2^2
                double gD[3], HD_[9];
                for (int a = 0; a < 3; a++) gD[a] = J * (-4 * q * D[a] / rc2);
                for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) HD_[3 * a + b] = J * ((a == b ? -4 * q / rc2 : 0) + 8 * D[a] * D[b] / (rc2 * rc2));
                int vid[6] = {F[3 * s], F[3 * s + 1], F[3 * s + 2], F[3 * t], F[3 * t + 1], F[3 * t + 2]};
                double sg[6] = {1. / 3, 1. / 3, 1. / 3, -1. / 3, -1. / 3, -1. / 3};
                if (grad) for (int m = 0; m < 6; m++) for (int a = 0; a < 3; a++) grad[3 * vid[m] + a] += sg[m] * gD[a];
                if (hess_cap > 0 && nh + 324 <= hess_cap)
                    for (int m = 0; m < 6; m++) for (int n = 0; n < 6; n++) for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) {
                        rows[nh] = 3 * vid[m] + a; cols[nh] = 3 * vid[n] + b; vals[nh] = sg[m] * sg[n] * HD_[3 * a + b]; nh++;
                    }
            }
        }
    }
    if (nhess) *nhess = nh; if (npairs) *npairs = np;
    return E;
}
}
