"""Sparse Cholesky through Apple Accelerate (spchol.cpp). factor(K) returns a Factor or None when K is not positive
definite."""
import ctypes as ct
import numpy as np
from scipy.sparse import tril
from shellmodel import here

lib = ct.CDLL(str(here / 'libspchol.dylib'))
P = ct.c_void_p
lib.chol_factor.restype = P
lib.chol_factor.argtypes = [ct.c_int, P, P, P, P]
lib.chol_solve.argtypes = [P, ct.c_int, P]
lib.chol_free.argtypes = [P]


class Factor:
    def __init__(self, h, n, keep):
        self.h, self.n, self.keep = h, n, keep

    def solve(self, b):
        x = np.ascontiguousarray(b, float).copy(); lib.chol_solve(self.h, self.n, x.ctypes.data_as(P)); return x

    def __del__(self):
        lib.chol_free(self.h)


def factor(K):
    L = tril(K, format='csc'); L.sort_indices()
    cp = np.ascontiguousarray(L.indptr, np.int64); ri = np.ascontiguousarray(L.indices, np.int32); v = np.ascontiguousarray(L.data, float)
    st = ct.c_int(0)
    h = lib.chol_factor(K.shape[0], cp.ctypes.data_as(P), ri.ctypes.data_as(P), v.ctypes.data_as(P), ct.byref(st))
    if st.value != 0:
        lib.chol_free(h); return None
    return Factor(h, K.shape[0], (cp, ri, v))
