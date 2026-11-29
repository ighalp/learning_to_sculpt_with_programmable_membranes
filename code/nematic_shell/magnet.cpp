// Magnetized patches of the shell: moments fixed in the material frame of their faces, dipolar interaction between
// magnetized faces and Zeeman energy in a uniform external field.
//
// Face frame (t = (a, b, c)): u = (b - a)/|b - a|, n = (b - a) x (c - a) / |.|, v = n x u. The moment of face t is
//     m_t(X) = M1_t u + M2_t v + M3_t n            (M_t programmed at fabrication; it turns with the face).
// Dipolar pair energy between magnetized faces s, t with centroid separation r = c_s - c_t:
//     U_st = cd [ m_s.m_t / q^3 - 3 (m_s.r)(m_t.r) / q^5 ] w(|r|),   q^2 = |r|^2 + a2 (finite patch size),
//     w(d) = (1 - d^2/rc^2)^2 for d < rc (smooth cutoff), 0 beyond.
// Zeeman energy: -sum_t m_t . B.
// Energies are evaluated in hyper-dual numbers, which gives exact gradients and Hessians (18 x 18 per pair, 9 x 9 per
// face). design_basis returns, for each pair, the derivatives with respect to the 18 coordinates of the nine bilinear
// coefficients T^{ab} (U_st = sum_ab M_s^a T^{ab} M_t^b), used by the inverse design at fixed geometry.
#include <cmath>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <thread>
#include <cstdint>

struct HD { double v, a, b, ab; };
static inline HD mk(double v) { return {v, 0, 0, 0}; }
static inline HD operator+(HD x, HD y) { return {x.v + y.v, x.a + y.a, x.b + y.b, x.ab + y.ab}; }
static inline HD operator-(HD x, HD y) { return {x.v - y.v, x.a - y.a, x.b - y.b, x.ab - y.ab}; }
static inline HD operator-(HD x) { return {-x.v, -x.a, -x.b, -x.ab}; }
static inline HD operator*(HD x, HD y) { return {x.v * y.v, x.a * y.v + x.v * y.a, x.b * y.v + x.v * y.b, x.ab * y.v + x.a * y.b + x.b * y.a + x.v * y.ab}; }
static inline HD operator*(double s, HD x) { return {s * x.v, s * x.a, s * x.b, s * x.ab}; }
static inline HD fn(HD x, double f, double f1, double f2) { return {f, f1 * x.a, f1 * x.b, f1 * x.ab + f2 * x.a * x.b}; }
static inline HD hsqrt(HD x) { double r = std::sqrt(x.v); return fn(x, r, 0.5 / r, -0.25 / (r * x.v)); }
static inline HD hpow(HD x, double p) { double v = std::pow(x.v, p); return fn(x, v, p * v / x.v, p * (p - 1) * v / (x.v * x.v)); }
static inline HD operator/(HD x, HD y) { HD iy = fn(y, 1 / y.v, -1 / (y.v * y.v), 2 / (y.v * y.v * y.v)); return x * iy; }

struct P3 { HD x, y, z; };
static inline P3 sub(P3 a, P3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline P3 add(P3 a, P3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline P3 scl(P3 a, HD s) { return {a.x * s, a.y * s, a.z * s}; }
static inline HD dot(P3 a, P3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline P3 cross(P3 a, P3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

// frame (u, v, n) and centroid of a face from its three vertices
static void frame(const P3* p, P3& u, P3& v, P3& n, P3& c) {
    P3 e1 = sub(p[1], p[0]), e2 = sub(p[2], p[0]);
    HD l = hsqrt(dot(e1, e1)); u = scl(e1, mk(1.0) / l);
    P3 cr = cross(e1, e2); HD ln = hsqrt(dot(cr, cr)); n = scl(cr, mk(1.0) / ln); v = cross(n, u);
    c = scl(add(add(p[0], p[1]), p[2]), mk(1.0 / 3));
}
static P3 moment(const P3& u, const P3& v, const P3& n, const double* M) {
    return add(add(scl(u, mk(M[0])), scl(v, mk(M[1]))), scl(n, mk(M[2])));
}
static HD pair_energy(const P3* P, const double* Ms, const double* Mt, double cd, double a2, double rc) {
    P3 us, vs, ns, cs, ut, vt, nt, ct;
    frame(P, us, vs, ns, cs); frame(P + 3, ut, vt, nt, ct);
    P3 ms = moment(us, vs, ns, Ms), mt = moment(ut, vt, nt, Mt);
    P3 r = sub(cs, ct); HD d2 = dot(r, r); HD q2 = d2 + mk(a2);
    HD w = mk(1.0) - d2 * mk(1.0 / (rc * rc)); w = w * w;
    return cd * ((dot(ms, mt) * hpow(q2, -1.5) - 3.0 * dot(ms, r) * dot(mt, r) * hpow(q2, -2.5)) * w);
}
static HD zeeman(const P3* P, const double* M, const double* B) {
    P3 u, v, n, c; frame(P, u, v, n, c); P3 m = moment(u, v, n, M);
    return -(m.x * mk(B[0]) + m.y * mk(B[1]) + m.z * mk(B[2]));
}
static inline HD& comp(P3& p, int k) { return k == 0 ? p.x : (k == 1 ? p.y : p.z); }

template <class Fn> static void parallel(int n, int nth, Fn fn) {
    std::vector<std::thread> th; int chunk = (n + nth - 1) / nth;
    for (int t = 0; t < nth; t++) { int a = t * chunk, b = std::min(n, a + chunk); if (a < b) th.emplace_back([=] { fn(a, b); }); }
    for (auto& x : th) x.join();
}

extern "C" {
// pairs: (npair, 2) face indices (magnetized faces within rc, from Python); mag: nf x 3 local moments.
// Returns energy; grad (3 nv) added if non-null; if hrows non-null, writes 324 Hessian entries per pair and 81 per
// magnetized face (Zeeman) in order: pairs first, then faces listed in zfaces.
double magnet_eval(int nv, const double* X, const int* F, const double* mag, int npair, const int* pairs, double cd,
                   double a2, double rc, int nz, const int* zfaces, const double* B, double* grad,
                   long* hrows, long* hcols, double* hvals, int nthreads) {
    std::vector<double> Ep(npair, 0.0), Ez(nz, 0.0);
    std::vector<double> gp(grad ? (size_t)npair * 18 : 0), gz(grad ? (size_t)nz * 9 : 0);
    bool hess = hrows != nullptr;
    parallel(npair, nthreads, [&](int lo, int hi) {
        for (int p = lo; p < hi; p++) {
            int s = pairs[2 * p], t = pairs[2 * p + 1]; int vid[6] = {F[3 * s], F[3 * s + 1], F[3 * s + 2], F[3 * t], F[3 * t + 1], F[3 * t + 2]};
            P3 Pt[6]; for (int m = 0; m < 6; m++) Pt[m] = {mk(X[3 * vid[m]]), mk(X[3 * vid[m] + 1]), mk(X[3 * vid[m] + 2])};
            if (!grad && !hess) { Ep[p] = pair_energy(Pt, mag + 3 * s, mag + 3 * t, cd, a2, rc).v; continue; }
            for (int i = 0; i < 18; i++) for (int j = i; j < 18; j++) {
                if (!hess && j != i) continue;
                comp(Pt[i / 3], i % 3).a = 1; comp(Pt[j / 3], j % 3).b = 1;
                HD e = pair_energy(Pt, mag + 3 * s, mag + 3 * t, cd, a2, rc);
                comp(Pt[i / 3], i % 3).a = 0; comp(Pt[j / 3], j % 3).b = 0;
                if (i == j) { if (grad) gp[(size_t)p * 18 + i] = e.a; if (i == 0) Ep[p] = e.v; }
                if (hess) {
                    size_t base = (size_t)p * 324;
                    hrows[base + i * 18 + j] = 3 * vid[i / 3] + i % 3; hcols[base + i * 18 + j] = 3 * vid[j / 3] + j % 3; hvals[base + i * 18 + j] = e.ab;
                    hrows[base + j * 18 + i] = 3 * vid[j / 3] + j % 3; hcols[base + j * 18 + i] = 3 * vid[i / 3] + i % 3; hvals[base + j * 18 + i] = e.ab;
                }
            }
        }
    });
    bool field = B && (B[0] != 0 || B[1] != 0 || B[2] != 0);
    if (field) parallel(nz, nthreads, [&](int lo, int hi) {
        for (int k = lo; k < hi; k++) {
            int t = zfaces[k]; int vid[3] = {F[3 * t], F[3 * t + 1], F[3 * t + 2]};
            P3 Pt[3]; for (int m = 0; m < 3; m++) Pt[m] = {mk(X[3 * vid[m]]), mk(X[3 * vid[m] + 1]), mk(X[3 * vid[m] + 2])};
            if (!grad && !hess) { Ez[k] = zeeman(Pt, mag + 3 * t, B).v; continue; }
            for (int i = 0; i < 9; i++) for (int j = i; j < 9; j++) {
                if (!hess && j != i) continue;
                comp(Pt[i / 3], i % 3).a = 1; comp(Pt[j / 3], j % 3).b = 1;
                HD e = zeeman(Pt, mag + 3 * t, B);
                comp(Pt[i / 3], i % 3).a = 0; comp(Pt[j / 3], j % 3).b = 0;
                if (i == j) { if (grad) gz[(size_t)k * 9 + i] = e.a; if (i == 0) Ez[k] = e.v; }
                if (hess) {
                    size_t base = (size_t)npair * 324 + (size_t)k * 81;
                    hrows[base + i * 9 + j] = 3 * vid[i / 3] + i % 3; hcols[base + i * 9 + j] = 3 * vid[j / 3] + j % 3; hvals[base + i * 9 + j] = e.ab;
                    hrows[base + j * 9 + i] = 3 * vid[j / 3] + j % 3; hcols[base + j * 9 + i] = 3 * vid[i / 3] + i % 3; hvals[base + j * 9 + i] = e.ab;
                }
            }
        }
    });
    double E = 0; for (double e : Ep) E += e; for (double e : Ez) E += e;
    if (grad) {
        for (int p = 0; p < npair; p++) {
            int s = pairs[2 * p], t = pairs[2 * p + 1]; int vid[6] = {F[3 * s], F[3 * s + 1], F[3 * s + 2], F[3 * t], F[3 * t + 1], F[3 * t + 2]};
            for (int i = 0; i < 18; i++) grad[3 * vid[i / 3] + i % 3] += gp[(size_t)p * 18 + i];
        }
        if (field) for (int k = 0; k < nz; k++) {
            int t = zfaces[k]; for (int i = 0; i < 9; i++) grad[3 * F[3 * t + i / 3] + i % 3] += gz[(size_t)k * 9 + i];
        }
    }
    return E;
}

// design: for each pair, d T^{ab} / d X (9 x 18) at the current geometry, so that the pair force is
// sum_ab M_s^a M_t^b dT^{ab}/dX. out: npair x 9 x 18.
void design_basis(int nv, const double* X, const int* F, int npair, const int* pairs, double cd, double a2, double rc,
                  double* out, int nthreads) {
    parallel(npair, nthreads, [&](int lo, int hi) {
        for (int p = lo; p < hi; p++) {
            int s = pairs[2 * p], t = pairs[2 * p + 1]; int vid[6] = {F[3 * s], F[3 * s + 1], F[3 * s + 2], F[3 * t], F[3 * t + 1], F[3 * t + 2]};
            P3 Pt[6]; for (int m = 0; m < 6; m++) Pt[m] = {mk(X[3 * vid[m]]), mk(X[3 * vid[m] + 1]), mk(X[3 * vid[m] + 2])};
            for (int ab = 0; ab < 9; ab++) {
                double Ms[3] = {0, 0, 0}, Mt[3] = {0, 0, 0}; Ms[ab / 3] = 1; Mt[ab % 3] = 1;
                for (int i = 0; i < 18; i++) {
                    comp(Pt[i / 3], i % 3).a = 1;
                    HD e = pair_energy(Pt, Ms, Mt, cd, a2, rc);
                    comp(Pt[i / 3], i % 3).a = 0;
                    out[((size_t)p * 9 + ab) * 18 + i] = e.a;
                }
            }
        }
    });
}

// Zeeman force basis per face: d(-m_t . B)/dX for unit local moments (3 x 9 per face), for the control design.
void zeeman_basis(int nv, const double* X, const int* F, int nz, const int* zfaces, const double* B, double* out, int nthreads) {
    parallel(nz, nthreads, [&](int lo, int hi) {
        for (int k = lo; k < hi; k++) {
            int t = zfaces[k]; P3 Pt[3];
            for (int m = 0; m < 3; m++) Pt[m] = {mk(X[3 * F[3 * t + m]]), mk(X[3 * F[3 * t + m] + 1]), mk(X[3 * F[3 * t + m] + 2])};
            for (int c = 0; c < 3; c++) {
                double M[3] = {0, 0, 0}; M[c] = 1;
                for (int i = 0; i < 9; i++) {
                    comp(Pt[i / 3], i % 3).a = 1; HD e = zeeman(Pt, M, B); comp(Pt[i / 3], i % 3).a = 0;
                    out[((size_t)k * 3 + c) * 9 + i] = e.a;
                }
            }
        }
    });
}
}
