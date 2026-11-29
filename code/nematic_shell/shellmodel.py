"""Closed nematic-elastomer shell programmed to relax from a sphere to the head.

Material (per face t, in the sphere reference state, which is stress free before activation):
  programmed metric gbar_t = lam1_t^2 n n^T + lam2_t^2 m m^T  (director n_t, spontaneous stretches lam1, lam2),
stored as the rest edge Gram matrix Gbar_t; programmed rest dihedral angles thetabar_e.
Energy (units: mu h = 1, drag coefficient 1):
  H = sum_t (Abar_t / 2) [tr(Gbar^-1 G) + det Gbar / det G - 3]         incompressible neo-Hookean sheet
    + sum_e k_e wrap(theta_e - thetabar_e)^2,  k_e = c_b B lbar_e^2 / (Abar_a + Abar_b),  B = h^2 / 3
    + sum_pairs b(d),  b = -kappa_s (d - h_s)^2 ln(d / h_s) for d < h_s    steric excluded volume at the sheet
                                                                        thickness h_s, vertex-triangle and edge-edge pairs
    + sum_{s<t} c (xi_s . xi_t) phi(|c_s - c_t|), phi = (1 - d^2/rc^2)^2   Hebbian contact between face patches with
                                                                        charges xi_s (P components), centroids c_s
    + dipolar energy of magnetized faces and Zeeman energy -sum m_t . B   (magnet.cpp; moments fixed in the face
                                                                        frames, set by set_magnets; field Bfield)
    + p_e (V - V*) - Pi V* ln(V / V*)                                   enclosed isothermal gas: internal pressure
                                                                        Pi V*/V, external p_e (Pi = p_e: balanced at V*)
Both pair terms act only between topologically distant parts (no vertex of one within k rings of the other);
nearer parts interact through the elasticity of the sheet.
c_b makes the hinge energy of the sphere equal to (B/2) int |b|^2 dA. Every weight uses the programmed (rest)
geometry, never the preparation. Drag: M_i = barycentric rest area of vertex i.
"""
import ctypes as ct
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, coo_matrix

here = Path(__file__).resolve().parent
lib = ct.CDLL(str(here / 'libshell.dylib'))
P = ct.c_void_p
lib.shell_eval.restype = ct.c_double
lib.shell_eval.argtypes = [ct.c_int, P, ct.c_int, P, P, P, P, ct.c_int, P, P, P, P, P]
lib.shell_hess.argtypes = [ct.c_int, P, ct.c_int, P, P, P, P, ct.c_int, P, P, P, P, P, P, ct.c_long, ct.c_int, ct.c_int]
clib = ct.CDLL(str(here / 'libcontact.dylib'))
clib.contacts.argtypes = [ct.c_int, P, P]
blib = ct.CDLL(str(here / 'libcontact_barrier.dylib'))
blib.contact_eval.restype = ct.c_double
blib.contact_eval.argtypes = [ct.c_int, P, ct.c_int, P, ct.c_int, P, ct.c_double, ct.c_double, P, ct.c_long, P, P, P, P, P, P, P, P, P, P]
mlib = ct.CDLL(str(here / 'libmagnet.dylib'))
mlib.magnet_eval.restype = ct.c_double
mlib.magnet_eval.argtypes = [ct.c_int, P, P, P, ct.c_int, P, ct.c_double, ct.c_double, ct.c_double, ct.c_int, P, P, P, P, P, P, ct.c_int]
mlib.design_basis.argtypes = [ct.c_int, P, P, ct.c_int, P, ct.c_double, ct.c_double, ct.c_double, P, ct.c_int]
mlib.zeeman_basis.argtypes = [ct.c_int, P, P, ct.c_int, P, P, P, ct.c_int]
blib.set_cap_far.argtypes = [ct.c_int]
blib.hebb_eval.restype = ct.c_double
blib.hebb_eval.argtypes = [ct.c_int, P, ct.c_int, P, ct.c_int, P, ct.c_double, ct.c_double, P, P, P, ct.c_long, P, P, P, P, P, ct.c_long, P]


def ring_exclusion(F, nv, k):
    """sorted lists of the vertices within k rings of each vertex (CSR)"""
    from scipy.sparse import identity
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(nv, nv)).tocsr(); A = ((A + A.T) > 0).astype(np.int8)
    R = identity(nv, format='csr', dtype=np.int8)
    for _ in range(k):
        R = ((R + R @ A) > 0).astype(np.int8)
    R = R.tocsr(); R.sort_indices()
    return np.ascontiguousarray(R.indptr, np.int64), np.ascontiguousarray(R.indices, np.int32)


def ptr(a):
    return a.ctypes.data_as(P)


def gram(P_, F):
    e1, e2 = P_[F[:, 1]] - P_[F[:, 0]], P_[F[:, 2]] - P_[F[:, 0]]
    return np.stack([(e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)], 1)


def inv_gram(g):
    d = g[:, 0] * g[:, 2] - g[:, 1] ** 2
    return np.ascontiguousarray(np.stack([g[:, 2] / d, -g[:, 1] / d, g[:, 0] / d], 1)), d


def hinges(F):
    """interior edges (i, j, k, l): face (i, j, k) and face (j, i, l)"""
    d = {}
    for t, f in enumerate(F):
        for m in range(3):
            d[(f[m], f[(m + 1) % 3])] = f[(m + 2) % 3]
    H = [(i, j, k, d[(j, i)]) for (i, j), k in d.items() if i < j]
    return np.ascontiguousarray(np.array(H, np.int32))


def dihedral(X, H):
    i, j, k, l = H.T
    e = X[j] - X[i]; n0 = np.cross(e, X[k] - X[i]); n1 = np.cross(X[l] - X[i], e)
    n0 /= np.linalg.norm(n0, axis=1)[:, None]; n1 /= np.linalg.norm(n1, axis=1)[:, None]
    eh = e / np.linalg.norm(e, axis=1)[:, None]
    return np.arctan2((eh * np.cross(n0, n1)).sum(1), (n0 * n1).sum(1))


def matpow_gram(Gs, Gx, a):
    """rest Gram at activation a: Gs (Gs^-1 Gx)^a, the metric interpolated geometrically along the principal
    stretches between the sphere (a = 0) and the programmed metric (a = 1)."""
    if np.isscalar(a) and a == 1.0:
        return Gx.copy()
    if np.isscalar(a) and a == 0.0:
        return Gs.copy()
    a = np.asarray(a, float)
    if a.ndim:                                      # per-face activation
        a = a[:, None]
    S = np.stack([np.stack([Gs[:, 0], Gs[:, 1]], 1), np.stack([Gs[:, 1], Gs[:, 2]], 1)], 1)
    X = np.stack([np.stack([Gx[:, 0], Gx[:, 1]], 1), np.stack([Gx[:, 1], Gx[:, 2]], 1)], 1)
    L = np.linalg.cholesky(S); Li = np.linalg.inv(L)
    Cs = Li @ X @ Li.transpose(0, 2, 1)                 # symmetric version of Gs^-1 Gx
    w, V = np.linalg.eigh(Cs)
    Ca = V @ ((w ** a)[:, :, None] * V.transpose(0, 2, 1))
    R = L @ Ca @ L.transpose(0, 2, 1)
    return np.stack([R[:, 0, 0], R[:, 0, 1], R[:, 1, 1]], 1)


class Shell:
    def __init__(self, X0, F, Gbar, thbar, h=0.02, pe=0.1, Vstar=None, nthreads=8):
        self.F = np.ascontiguousarray(F, np.int32); self.nv = len(X0); self.nf = len(F)
        self.H = hinges(self.F); self.ne = len(self.H); self.nth = nthreads
        self.h = h; self.B = h * h / 3
        self.set_rest(Gbar, thbar)
        self.pe = pe; self.Vstar = Vstar; self.Pi = None
        E = np.concatenate([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]]); E = np.unique(np.sort(E, axis=1), axis=0)
        self.edges = np.ascontiguousarray(E, np.int32); self.dhat = 0.0; self.kappa = 1.0
        self.exptr, self.exidx = ring_exclusion(self.F, self.nv, 3)
        self.xi = None; self.hcoef = 1.0; self.rc = 0.05; self.rv = None
        self.mag = None; self.mfaces = None; self.cd = 1.0; self.ma2 = 0.0; self.mrc = 0.3; self.Bfield = np.zeros(3)
        self._pattern()

    def set_magnets(self, faces, M, cd=1.0, a=None, rc=0.3):
        """magnetized faces (indices) with local moments M (len(faces) x 3: components along u, v, n of the face)"""
        self.mfaces = np.ascontiguousarray(faces, np.int32); self.mag = np.zeros((self.nf, 3)); self.mag[faces] = M
        self.mag = np.ascontiguousarray(self.mag); self.cd = cd; self.mrc = rc
        L = np.sqrt(np.median(self.Abar)); self.ma2 = (0.5 * L if a is None else a) ** 2
        # face pairs among the magnetized faces that are near on the surface (some vertices within 3 rings)
        fv = self.F[self.mfaces]; ring = [set(self.exidx[self.exptr[v]:self.exptr[v + 1]].tolist()) for v in range(self.nv)]
        vert_faces = {}
        for k, f_ in enumerate(self.mfaces):
            for v in self.F[f_]:
                vert_faces.setdefault(v, []).append(f_)
        near = set()
        for k, f_ in enumerate(self.mfaces):
            reach = set().union(*[ring[v] for v in self.F[f_]])
            for v in reach:
                for g_ in vert_faces.get(v, ()):
                    if g_ != f_:
                        near.add(min(f_, g_) * self.nf + max(f_, g_))
        self.mnear = np.array(sorted(near), np.int64)

    def zeeman_force(self, X):
        """force of the external field alone, -grad H_Z"""
        if self.mfaces is None or not np.any(self.Bfield != 0):
            return np.zeros(3 * self.nv)
        g = np.zeros(3 * self.nv); X = np.ascontiguousarray(X, float); B = np.ascontiguousarray(self.Bfield, float)
        mlib.magnet_eval(self.nv, ptr(X), ptr(self.F), ptr(self.mag), 0, None, self.cd, self.ma2, self.mrc,
                         len(self.mfaces), ptr(self.mfaces), ptr(B), ptr(g), None, None, None, self.nth)
        return -g

    def mag_pairs(self, X):
        from scipy.spatial import cKDTree
        if self.mfaces is None or len(self.mfaces) < 2:
            return np.zeros((0, 2), np.int32)
        c = X[self.F[self.mfaces]].mean(1); pr = np.array(sorted(cKDTree(c).query_pairs(self.mrc)), dtype=np.int64).reshape(-1, 2)
        fp = self.mfaces[pr]
        if len(fp):
            # near-field interactions within the same piece of sheet (any vertices within 3 rings) belong to the
            # constitutive law of the magnetized sheet; only topologically distant patches interact as dipoles
            key = np.minimum(fp[:, 0], fp[:, 1]).astype(np.int64) * self.nf + np.maximum(fp[:, 0], fp[:, 1])
            fp = fp[~np.isin(key, self.mnear)]
        return np.ascontiguousarray(fp, np.int32)

    def cap_far(self, on=True):
        """steric range of distant pairs capped by the local ranges (half the smallest gap in the given states)"""
        blib.set_cap_far(int(on))

    def local_ranges(self, states, rmax):
        """per-vertex range for near pairs: half the smallest gap of the vertex to any non-incident primitive in the
        given states, capped at rmax"""
        rv = np.full(self.nv, rmax)
        for Y in states:
            vm = np.full(self.nv, np.inf); Y = np.ascontiguousarray(Y, float); dm = np.zeros(1); npr = np.zeros(1, np.int32)
            blib.contact_eval(self.nv, ptr(Y), self.nf, ptr(self.F), len(self.edges), ptr(self.edges), 3 * rmax, 1.0, None, 0,
                              None, None, None, None, ptr(dm), ptr(npr), ptr(self.exptr), ptr(self.exidx), None, ptr(vm))
            rv = np.minimum(rv, 0.5 * vm)
        self.rv = np.ascontiguousarray(rv)
        return self.rv

    def set_rest(self, Gbar, thbar):
        self.Gbar = np.ascontiguousarray(Gbar, float)
        self.gbi, self.detgb = inv_gram(self.Gbar)
        self.Abar = 0.5 * np.sqrt(self.detgb)
        self.wf = np.ascontiguousarray(0.5 * self.Abar)          # (mu h / 2) Abar
        self.thbar = np.ascontiguousarray(thbar, float)
        # rest edge lengths: area-weighted mean over the two faces holding the edge
        F = self.F; l2 = np.stack([self.Gbar[:, 0], self.Gbar[:, 0] + self.Gbar[:, 2] - 2 * self.Gbar[:, 1], self.Gbar[:, 2]], 1)
        key = {}
        for t, f in enumerate(F):
            for m, (a, b) in enumerate(((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))):
                key.setdefault((min(a, b), max(a, b)), []).append((t, np.sqrt(l2[t, m])))
        A = self.Abar; lb = np.empty(self.ne); Ae = np.empty(self.ne)
        for e, (i, j, k, l) in enumerate(self.H):
            lst = key[(min(i, j), max(i, j))]
            lb[e] = sum(A[t] * L for t, L in lst) / sum(A[t] for t, _ in lst); Ae[e] = sum(A[t] for t, _ in lst)
        self.lbar, self.Ae = lb, Ae
        self.mass = np.bincount(F.ravel(), weights=np.repeat(self.Abar / 3, 3), minlength=self.nv)

    def calibrate_bending(self, Xsphere):
        """c_b from a sphere: hinge energy = (B/2) int |b|^2 dA = 4 pi B for any radius."""
        th = dihedral(Xsphere, self.H)
        e = Xsphere[self.H[:, 1]] - Xsphere[self.H[:, 0]]; l2 = (e * e).sum(1)
        A = 0.5 * np.linalg.norm(np.cross(Xsphere[self.F[:, 1]] - Xsphere[self.F[:, 0]], Xsphere[self.F[:, 2]] - Xsphere[self.F[:, 0]]), axis=1)
        d = {}
        for t, f in enumerate(self.F):
            for m in range(3):
                d[(f[m], f[(m + 1) % 3])] = t
        Ae = np.array([A[d[(i, j)]] + A[d[(j, i)]] for i, j, k, l in self.H])
        self.cb = 4 * np.pi / ((l2 / Ae) * th ** 2).sum()
        self.set_kb()

    def set_kb(self):
        self.kb = np.ascontiguousarray(self.cb * self.B * self.lbar ** 2 / self.Ae)

    def _pattern(self):
        F, H, nv = self.F, self.H, self.nv
        rows, cols = [], []
        for elem, n in ((F, 3), (H, 4)):
            dof = (3 * elem[:, :, None] + np.arange(3)).reshape(len(elem), 3 * n)
            rows.append(np.repeat(dof, 3 * n, axis=1).ravel()); cols.append(np.tile(dof, (1, 3 * n)).ravel())
        r = np.concatenate(rows); c = np.concatenate(cols)
        key = r.astype(np.int64) * (3 * nv) + c
        uk, inv = np.unique(key, return_inverse=True)
        self.prow = (uk // (3 * nv)).astype(np.int64); self.pcol = (uk % (3 * nv)).astype(np.int64)
        self.posf = np.ascontiguousarray(inv[:len(rows[0])].astype(np.int64))
        self.posh = np.ascontiguousarray(inv[len(rows[0]):].astype(np.int64))
        self.nvals = len(uk)
        A = csr_matrix((np.arange(self.nvals, dtype=float) + 1, (self.prow, self.pcol)), shape=(3 * nv, 3 * nv))
        self.csr_order = (A.data - 1).astype(np.int64); self.indptr, self.indices = A.indptr, A.indices

    # ---- volume
    def volume(self, X):
        F = self.F
        return (X[F[:, 0]] * np.cross(X[F[:, 1]], X[F[:, 2]])).sum() / 6

    def volume_grad(self, X):
        F = self.F; g = np.zeros_like(X)
        np.add.at(g, F[:, 0], np.cross(X[F[:, 1]], X[F[:, 2]])); np.add.at(g, F[:, 1], np.cross(X[F[:, 2]], X[F[:, 0]]))
        np.add.at(g, F[:, 2], np.cross(X[F[:, 0]], X[F[:, 1]]))
        return g / 6

    def energy(self, X, grad=False):
        X = np.ascontiguousarray(X, float); g = np.zeros(3 * self.nv) if grad else None; parts = np.zeros(2)
        E = lib.shell_eval(self.nv, ptr(X), self.nf, ptr(self.F), ptr(self.gbi), ptr(self.detgb), ptr(self.wf),
                           self.ne, ptr(self.H), ptr(self.thbar), ptr(self.kb), ptr(g) if grad else None, ptr(parts))
        V = self.volume(X)
        if not np.isfinite(E) or V <= 0:
            return (np.inf, None, None) if grad else np.inf
        Eg = 0.0
        Pi = self.pe if self.Pi is None else self.Pi
        if self.pe > 0 or Pi > 0:
            Vs = self.Vstar; Eg = self.pe * (V - Vs) - Pi * Vs * np.log(V / Vs)
            if grad:
                g += (self.pe - Pi * Vs / V) * self.volume_grad(X).ravel()
        Ec = 0.0; Eh = 0.0
        if self.dhat > 0:
            gc = np.zeros(3 * self.nv) if grad else None
            dm, npairs = np.zeros(1), np.zeros(1, np.int32)
            Ec = blib.contact_eval(self.nv, ptr(X), self.nf, ptr(self.F), len(self.edges), ptr(self.edges), self.dhat, self.kappa,
                                   ptr(gc) if grad else None, 0, None, None, None, None, ptr(dm), ptr(npairs), ptr(self.exptr), ptr(self.exidx),
                                   ptr(self.rv) if self.rv is not None else None, None)
            if not np.isfinite(Ec):
                return (np.inf, None, None) if grad else np.inf
            if grad:
                g += gc
            self.last_contact = (dm[0], npairs[0])
        if self.xi is not None:
            gh = np.zeros(3 * self.nv) if grad else None; nps = np.zeros(1, np.int64)
            Eh = blib.hebb_eval(self.nv, ptr(X), self.nf, ptr(self.F), self.xi.shape[1], ptr(self.xi), self.hcoef, self.rc,
                                ptr(self.exptr), ptr(self.exidx), ptr(gh) if grad else None, 0, None, None, None, None, None, 0, ptr(nps))
            if grad:
                g += gh
            self.last_hebb = int(nps[0])
        Em_ = 0.0
        if self.mfaces is not None:
            pr = self.mag_pairs(X); gm = np.zeros(3 * self.nv) if grad else None; B = np.ascontiguousarray(self.Bfield, float)
            Em_ = mlib.magnet_eval(self.nv, ptr(X), ptr(self.F), ptr(self.mag), len(pr), ptr(pr), self.cd, self.ma2, self.mrc,
                                   len(self.mfaces), ptr(self.mfaces), ptr(B), ptr(gm) if grad else None, None, None, None, self.nth)
            if grad:
                g += gm
        self.last_parts = (parts[0], parts[1], Eg, Ec, Eh, Em_)
        if grad:
            return E + Eg + Ec + Eh + Em_, g, V
        return E + Eg + Ec + Eh + Em_

    def hessian(self, X, project=True):
        X = np.ascontiguousarray(X, float); vals = np.zeros(self.nvals)
        lib.shell_hess(self.nv, ptr(X), self.nf, ptr(self.F), ptr(self.gbi), ptr(self.detgb), ptr(self.wf), self.ne,
                       ptr(self.H), ptr(self.thbar), ptr(self.kb), ptr(self.posf), ptr(self.posh), ptr(vals), self.nvals,
                       int(project), self.nth)
        K = csr_matrix((vals[self.csr_order], self.indices, self.indptr), shape=(3 * self.nv, 3 * self.nv))
        def add(K, n, r, c, v, blk):
            if not n:
                return K
            Hp = v[:n].reshape(-1, blk, blk)
            if project:
                w, U = np.linalg.eigh(Hp); Hp = (U * np.maximum(w, 0)[:, None, :]) @ U.transpose(0, 2, 1)
            return K + coo_matrix((Hp.ravel(), (r[:n], c[:n])), shape=K.shape).tocsr()
        if self.dhat > 0:
            cap = 144 * 20000; r = np.zeros(cap, np.int64); c = np.zeros(cap, np.int64); v = np.zeros(cap); nh = np.zeros(1, np.int64)
            blib.contact_eval(self.nv, ptr(X), self.nf, ptr(self.F), len(self.edges), ptr(self.edges), self.dhat, self.kappa,
                              None, cap, ptr(r), ptr(c), ptr(v), ptr(nh), None, None, ptr(self.exptr), ptr(self.exidx),
                              ptr(self.rv) if self.rv is not None else None, None)
            K = add(K, int(nh[0]), r, c, v, 12)
        if self.xi is not None:
            cap = 324 * 20000; r = np.zeros(cap, np.int64); c = np.zeros(cap, np.int64); v = np.zeros(cap); nh = np.zeros(1, np.int64)
            blib.hebb_eval(self.nv, ptr(X), self.nf, ptr(self.F), self.xi.shape[1], ptr(self.xi), self.hcoef, self.rc,
                           ptr(self.exptr), ptr(self.exidx), None, cap, ptr(r), ptr(c), ptr(v), ptr(nh), None, 0, None)
            K = add(K, int(nh[0]), r, c, v, 18)
        if self.mfaces is not None:
            pr = self.mag_pairs(X); B = np.ascontiguousarray(self.Bfield, float); field = np.any(B != 0)
            n = 324 * len(pr) + (81 * len(self.mfaces) if field else 0)
            if n:
                r = np.zeros(n, np.int64); c = np.zeros(n, np.int64); v = np.zeros(n)
                mlib.magnet_eval(self.nv, ptr(X), ptr(self.F), ptr(self.mag), len(pr), ptr(pr), self.cd, self.ma2, self.mrc,
                                 len(self.mfaces), ptr(self.mfaces), ptr(B), None, ptr(r), ptr(c), ptr(v), self.nth)
                K = add(K, 324 * len(pr), r, c, v, 18)
                if field:
                    o = 324 * len(pr); K = add(K, n - o, r[o:], c[o:], v[o:], 9)
        return K

    def hebb_pairs(self, X, cap=2000000):
        """active Hebbian face pairs (s, t) at X"""
        X = np.ascontiguousarray(X, float); out = np.zeros(2 * cap, np.int32); n = np.zeros(1, np.int64)
        xi = np.zeros((self.nf, 1))
        blib.hebb_eval(self.nv, ptr(X), self.nf, ptr(self.F), 1, ptr(xi), 1.0, self.rc, ptr(self.exptr), ptr(self.exidx),
                       None, 0, None, None, None, None, ptr(out), cap, ptr(n))
        return out[:2 * int(n[0])].reshape(-1, 2)

    def crossings(self, X):
        """number of transverse intersections between non-adjacent faces (discrete check of a state)"""
        return self.contacts(X)

    def gas_rank1(self, X):
        """the positive rank-one part of the gas Hessian, pe V*/V^2 gV gV^T (the pe (1 - V*/V) Hess V part is left
        out of the Newton matrix)."""
        Pi = self.pe if self.Pi is None else self.Pi
        if Pi <= 0:
            return 0.0, None
        V = self.volume(X); return Pi * self.Vstar / V ** 2, self.volume_grad(X).ravel()

    def gas_hessV(self, X):
        """the pressure part of the gas Hessian, (pe - Pi V*/V) Hess V (sparse; -dp Hess V at a balanced state)"""
        Pi = self.pe if self.Pi is None else self.Pi
        V = self.volume(X); c = (self.pe - Pi * self.Vstar / V) / 6; F = self.F
        def skew(v):
            z = np.zeros((len(v), 3, 3)); z[:, 0, 1], z[:, 0, 2], z[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
            return z - z.transpose(0, 2, 1)
        rows, cols, vals = [], [], []
        for a, b, cc in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            # d2V/dx_a dx_b = -[x_c]x / 6 (V = x_a . (x_b x x_c) / 6, cyclic)
            blk = -c * skew(X[F[:, cc]])
            for (p, q, B) in ((a, b, blk), (b, a, blk.transpose(0, 2, 1))):
                r = 3 * F[:, p][:, None, None] + np.arange(3)[None, :, None]; cl = 3 * F[:, q][:, None, None] + np.arange(3)[None, None, :]
                rows.append(np.broadcast_to(r, B.shape).ravel()); cols.append(np.broadcast_to(cl, B.shape).ravel()); vals.append(B.ravel())
        return coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * self.nv, 3 * self.nv)).tocsr()

    def contacts(self, X):
        X = np.ascontiguousarray(X, float)
        return clib.contacts(self.nf, ptr(X), ptr(self.F))


def registered_rms(X, Y, w):
    """material-point rms distance after the best proper rigid motion, weights w (sum 1)"""
    a = X - w @ X; b = Y - w @ Y
    u, _, v = np.linalg.svd((w[:, None] * a).T @ b)
    Q = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
    return np.sqrt(w @ ((a @ Q - b) ** 2).sum(1))
