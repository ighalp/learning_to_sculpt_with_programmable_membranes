// Closed elastic (nematic elastomer) shell: membrane and hinge-bending energy, gradient and projected Hessian.
//
// Membrane, per face t with rest edge Gram matrix Gb (from the programmed metric) and current Gram G = E^T E,
// E = [x_b - x_a, x_c - x_a]: incompressible neo-Hookean sheet
//     W_t = w_t [ tr(Gb^-1 G) + det Gb / det G - 3 ],   w_t = mu h Abar_t / 2,
// zero iff G = Gb, divergent as the face area goes to zero (no numerical area floor is needed).
// Bending, per interior edge e = (i, j) with opposite vertices k (face i, j, k) and l (face j, i, l):
//     W_e = k_e cos^4(thetabar_e/2) [2 tan(theta_e/2) - 2 tan(thetabar_e/2)]^2,  theta_e the signed dihedral angle:
// stiffness k_e for small deviations from thetabar_e at any rest angle, divergent as |theta_e| -> pi (two adjacent
// faces cannot fold into each other: excluded volume between neighbours).
// Gradients are analytic; element Hessians are exact (forward-mode dual numbers on the analytic gradient), and
// each element Hessian is projected onto the positive semidefinite cone (Jacobi eigen-decomposition) before
// assembly. Build: see build.sh.
#include <cmath>
#include <vector>
#include <thread>
#include <algorithm>

struct D { double v, d; };
static inline D operator+(D a, D b) { return {a.v + b.v, a.d + b.d}; }
static inline D operator-(D a, D b) { return {a.v - b.v, a.d - b.d}; }
static inline D operator-(D a) { return {-a.v, -a.d}; }
static inline D operator*(D a, D b) { return {a.v * b.v, a.d * b.v + a.v * b.d}; }
static inline D operator/(D a, D b) { return {a.v / b.v, (a.d * b.v - a.v * b.d) / (b.v * b.v)}; }
static inline D operator*(double s, D a) { return {s * a.v, s * a.d}; }
static inline D operator*(D a, double s) { return {s * a.v, s * a.d}; }
static inline D operator+(D a, double s) { return {a.v + s, a.d}; }
static inline D operator-(D a, double s) { return {a.v - s, a.d}; }
static inline D operator+(double s, D a) { return {a.v + s, a.d}; }
static inline D operator-(double s, D a) { return {s - a.v, -a.d}; }
static inline D operator/(double s, D a) { return {s / a.v, -s * a.d / (a.v * a.v)}; }
static inline D sqrt(D a) { double r = std::sqrt(a.v); return {r, a.d / (2 * r)}; }
static inline D tan(D a) { double t = std::tan(a.v); return {t, a.d * (1 + t * t)}; }
static inline D atan2(D y, D x) { double q = x.v * x.v + y.v * y.v; return {std::atan2(y.v, x.v), (x.v * y.d - y.v * x.d) / q}; }
static inline double val(double a) { return a; }
static inline double val(D a) { return a.v; }

template <class T> struct V3 { T x, y, z; };
template <class T> static inline V3<T> sub(V3<T> a, V3<T> b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
template <class T> static inline T dot(V3<T> a, V3<T> b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
template <class T> static inline V3<T> cross(V3<T> a, V3<T> b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
template <class T> static inline V3<T> scl(V3<T> a, T s) { return {a.x * s, a.y * s, a.z * s}; }
template <class T> static inline V3<T> add(V3<T> a, V3<T> b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }

// ---- membrane: gradient of one face (g[9] for a, b, c); returns energy
template <class T>
static T face_grad(const T* xa, const T* xb, const T* xc, const double* gbi, double detgb, double w, T* g) {
    V3<T> a{xa[0], xa[1], xa[2]}, b{xb[0], xb[1], xb[2]}, c{xc[0], xc[1], xc[2]};
    V3<T> e1 = sub(b, a), e2 = sub(c, a);
    T G11 = dot(e1, e1), G12 = dot(e1, e2), G22 = dot(e2, e2);
    T det = G11 * G22 - G12 * G12;
    T k = T{detgb} / det;
    if constexpr (std::is_same<T, double>::value) {}
    T Gi11 = G22 / det, Gi12 = -G12 / det, Gi22 = G11 / det;
    T W11 = 2 * w * (T{gbi[0]} - k * Gi11), W12 = 2 * w * (T{gbi[1]} - k * Gi12), W22 = 2 * w * (T{gbi[2]} - k * Gi22);
    V3<T> g1 = add(scl(e1, W11), scl(e2, W12)), g2 = add(scl(e1, W12), scl(e2, W22));
    g[3] = g1.x; g[4] = g1.y; g[5] = g1.z; g[6] = g2.x; g[7] = g2.y; g[8] = g2.z;
    g[0] = -(g1.x + g2.x); g[1] = -(g1.y + g2.y); g[2] = -(g1.z + g2.z);
    return w * (T{gbi[0]} * G11 + 2 * T{gbi[1]} * G12 + T{gbi[2]} * G22 + k - 3.0);
}
template <> inline D face_grad<D>(const D* xa, const D* xb, const D* xc, const double* gbi, double detgb, double w, D* g) {
    V3<D> a{xa[0], xa[1], xa[2]}, b{xb[0], xb[1], xb[2]}, c{xc[0], xc[1], xc[2]};
    V3<D> e1 = sub(b, a), e2 = sub(c, a);
    D G11 = dot(e1, e1), G12 = dot(e1, e2), G22 = dot(e2, e2);
    D det = G11 * G22 - G12 * G12;
    D k = D{detgb, 0} / det;
    D Gi11 = G22 / det, Gi12 = -G12 / det, Gi22 = G11 / det;
    D W11 = 2 * w * (gbi[0] - k * Gi11), W12 = 2 * w * (gbi[1] - k * Gi12), W22 = 2 * w * (gbi[2] - k * Gi22);
    V3<D> g1 = add(scl(e1, W11), scl(e2, W12)), g2 = add(scl(e1, W12), scl(e2, W22));
    g[3] = g1.x; g[4] = g1.y; g[5] = g1.z; g[6] = g2.x; g[7] = g2.y; g[8] = g2.z;
    g[0] = -(g1.x + g2.x); g[1] = -(g1.y + g2.y); g[2] = -(g1.z + g2.z);
    return w * (gbi[0] * G11 + 2 * gbi[1] * G12 + gbi[2] * G22 + k - 3.0);
}

// ---- hinge: dihedral angle and its analytic gradient (g[12] for i, j, k, l)
template <class T>
static T hinge_theta(const T* xi, const T* xj, const T* xk, const T* xl, T* g) {
    V3<T> I{xi[0], xi[1], xi[2]}, J{xj[0], xj[1], xj[2]}, K{xk[0], xk[1], xk[2]}, L{xl[0], xl[1], xl[2]};
    V3<T> e = sub(J, I), uk = sub(K, I), ul = sub(L, I);
    V3<T> n0 = cross(e, uk), n1 = cross(ul, e);
    T le = sqrt(dot(e, e)), a = sqrt(dot(n0, n0)), b = sqrt(dot(n1, n1));
    V3<T> m0 = scl(n0, 1.0 / a), m1 = scl(n1, 1.0 / b), eh = scl(e, 1.0 / le);
    T th = atan2(dot(eh, cross(m0, m1)), dot(m0, m1));
    V3<T> gk = scl(m0, -le / a), gl = scl(m1, -le / b);
    V3<T> gj = scl(add(scl(gk, dot(uk, eh)), scl(gl, dot(ul, eh))), -1.0 / le);
    V3<T> gi = scl(add(add(gk, gl), gj), T{-1.0});
    T* o = g;
    o[0] = gi.x; o[1] = gi.y; o[2] = gi.z; o[3] = gj.x; o[4] = gj.y; o[5] = gj.z;
    o[6] = gk.x; o[7] = gk.y; o[8] = gk.z; o[9] = gl.x; o[10] = gl.y; o[11] = gl.z;
    return th;
}
template <class T> static inline T wrap(T d) {
    double v = val(d), w = std::fmod(v + M_PI, 2 * M_PI); if (w < 0) w += 2 * M_PI; w -= M_PI;
    return d - (v - w);
}
template <class T>
static T hinge_grad(const T* xi, const T* xj, const T* xk, const T* xl, double thb, double kb, T* g) {
    T th = hinge_theta(xi, xj, xk, xl, g);
    double c2 = std::cos(0.5 * thb); c2 *= c2;
    T tt = std::tan(0.5 * th);
    T q = (2.0 * tt - 2.0 * std::tan(0.5 * thb)) * c2;
    T dq = (1.0 + tt * tt) * c2;                        // dq / dtheta
    for (int m = 0; m < 12; m++) g[m] = 2.0 * kb * q * dq * g[m];
    return kb * q * q;
}
template <> inline D hinge_grad<D>(const D* xi, const D* xj, const D* xk, const D* xl, double thb, double kb, D* g) {
    D th = hinge_theta(xi, xj, xk, xl, g);
    double c2 = std::cos(0.5 * thb); c2 *= c2;
    D tt = tan(D{0.5 * th.v, 0.5 * th.d});
    D q = (2.0 * tt - 2.0 * std::tan(0.5 * thb)) * c2;
    D dq = (1.0 + tt * tt) * c2;
    for (int m = 0; m < 12; m++) g[m] = (2.0 * kb) * q * dq * g[m];
    return kb * q * q;
}

// ---- symmetric eigen-projection (cyclic Jacobi)
static void project_psd(double* A, int n) {
    double V[144], a[144];
    for (int i = 0; i < n * n; i++) a[i] = A[i];
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) V[i * n + j] = (i == j);
    for (int sweep = 0; sweep < 30; sweep++) {
        double off = 0; for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) off += a[i * n + j] * a[i * n + j];
        double sc = 0; for (int i = 0; i < n; i++) sc += a[i * n + i] * a[i * n + i];
        if (off <= 1e-24 * (sc + 1e-300)) break;
        for (int p = 0; p < n; p++) for (int q = p + 1; q < n; q++) {
            double apq = a[p * n + q]; if (std::fabs(apq) < 1e-300) continue;
            double tau = (a[q * n + q] - a[p * n + p]) / (2 * apq);
            double t = (tau >= 0 ? 1 : -1) / (std::fabs(tau) + std::sqrt(1 + tau * tau));
            double c = 1 / std::sqrt(1 + t * t), s = t * c;
            for (int k = 0; k < n; k++) { double akp = a[k * n + p], akq = a[k * n + q]; a[k * n + p] = c * akp - s * akq; a[k * n + q] = s * akp + c * akq; }
            for (int k = 0; k < n; k++) { double apk = a[p * n + k], aqk = a[q * n + k]; a[p * n + k] = c * apk - s * aqk; a[q * n + k] = s * apk + c * aqk; }
            for (int k = 0; k < n; k++) { double vkp = V[k * n + p], vkq = V[k * n + q]; V[k * n + p] = c * vkp - s * vkq; V[k * n + q] = s * vkp + c * vkq; }
        }
    }
    double lam[12]; bool neg = false;
    for (int i = 0; i < n; i++) { lam[i] = a[i * n + i]; if (lam[i] < 0) { lam[i] = 0; neg = true; } }
    if (!neg) return;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) {
        double s = 0; for (int k = 0; k < n; k++) s += V[i * n + k] * lam[k] * V[j * n + k];
        A[i * n + j] = s;
    }
}

struct Model {
    int nv, nf, ne; const double* X; const int* F; const double* gbi; const double* detgb; const double* wf;
    const int* H; const double* thb; const double* kb;
};

template <class Fn> static void parallel(int n, int nth, Fn fn) {
    std::vector<std::thread> th; int chunk = (n + nth - 1) / nth;
    for (int t = 0; t < nth; t++) { int a = t * chunk, b = std::min(n, a + chunk); if (a < b) th.emplace_back([=] { fn(a, b); }); }
    for (auto& x : th) x.join();
}

extern "C" {
// energy and gradient (grad may be null). Returns +inf if a face is degenerate.
double shell_eval(int nv, const double* X, int nf, const int* F, const double* gbi, const double* detgb, const double* wf,
                  int ne, const int* H, const double* thb, const double* kb, double* grad, double* parts) {
    double Em = 0, Eb = 0;
    if (grad) for (int i = 0; i < 3 * nv; i++) grad[i] = 0;
    for (int t = 0; t < nf; t++) {
        const int* f = F + 3 * t; double g[9];
        const double *a = X + 3 * f[0], *b = X + 3 * f[1], *c = X + 3 * f[2];
        double e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        double cr[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        if (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2] <= 1e-30) return INFINITY;
        Em += face_grad<double>(a, b, c, gbi + 3 * t, detgb[t], wf[t], g);
        if (grad) for (int m = 0; m < 3; m++) for (int d = 0; d < 3; d++) grad[3 * f[m] + d] += g[3 * m + d];
    }
    for (int e = 0; e < ne; e++) {
        const int* h = H + 4 * e; double g[12];
        Eb += hinge_grad<double>(X + 3 * h[0], X + 3 * h[1], X + 3 * h[2], X + 3 * h[3], thb[e], kb[e], g);
        if (grad) for (int m = 0; m < 4; m++) for (int d = 0; d < 3; d++) grad[3 * h[m] + d] += g[3 * m + d];
    }
    if (parts) { parts[0] = Em; parts[1] = Eb; }
    return Em + Eb;
}

// element Hessians (projected if project != 0) added into CSR values via precomputed positions
// posf: nf*81, posh: ne*144 indices into vals (row-major local 9x9 / 12x12).
void shell_hess(int nv, const double* X, int nf, const int* F, const double* gbi, const double* detgb, const double* wf,
                int ne, const int* H, const double* thb, const double* kb, const long* posf, const long* posh,
                double* vals, long nvals, int project, int nthreads) {
    std::vector<double> hf((size_t)nf * 81), hh((size_t)ne * 144);
    parallel(nf, nthreads, [&](int lo, int hi) {
        for (int t = lo; t < hi; t++) {
            const int* f = F + 3 * t; D x[9], g[9];
            for (int m = 0; m < 3; m++) for (int d = 0; d < 3; d++) x[3 * m + d] = {X[3 * f[m] + d], 0};
            double* Ht = hf.data() + (size_t)t * 81;
            for (int col = 0; col < 9; col++) {
                x[col].d = 1; face_grad<D>(x, x + 3, x + 6, gbi + 3 * t, detgb[t], wf[t], g); x[col].d = 0;
                for (int r = 0; r < 9; r++) Ht[r * 9 + col] = g[r].d;
            }
            for (int r = 0; r < 9; r++) for (int c = r + 1; c < 9; c++) { double s = 0.5 * (Ht[r * 9 + c] + Ht[c * 9 + r]); Ht[r * 9 + c] = Ht[c * 9 + r] = s; }
            if (project) project_psd(Ht, 9);
        }
    });
    parallel(ne, nthreads, [&](int lo, int hi) {
        for (int e = lo; e < hi; e++) {
            const int* h = H + 4 * e; D x[12], g[12];
            for (int m = 0; m < 4; m++) for (int d = 0; d < 3; d++) x[3 * m + d] = {X[3 * h[m] + d], 0};
            double* He = hh.data() + (size_t)e * 144;
            for (int col = 0; col < 12; col++) {
                x[col].d = 1; hinge_grad<D>(x, x + 3, x + 6, x + 9, thb[e], kb[e], g); x[col].d = 0;
                for (int r = 0; r < 12; r++) He[r * 12 + col] = g[r].d;
            }
            for (int r = 0; r < 12; r++) for (int c = r + 1; c < 12; c++) { double s = 0.5 * (He[r * 12 + c] + He[c * 12 + r]); He[r * 12 + c] = He[c * 12 + r] = s; }
            if (project) project_psd(He, 12);
        }
    });
    for (long i = 0; i < nvals; i++) vals[i] = 0;
    for (size_t i = 0; i < hf.size(); i++) vals[posf[i]] += hf[i];
    for (size_t i = 0; i < hh.size(); i++) vals[posh[i]] += hh[i];
}
}
