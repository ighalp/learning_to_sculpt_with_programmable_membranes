// Sparse Cholesky of a symmetric matrix (lower triangle in CSC) with Apple Accelerate. Returns 0 on success and a
// nonzero status when the matrix is not positive definite, which the integrator uses as the test of local
// convexity of the backward Euler step. Usage from Python through ctypes (spchol.py).
#include <Accelerate/Accelerate.h>
#include <vector>

struct Fac { SparseOpaqueFactorization_Double f; bool ok; };

extern "C" {
void* chol_factor(int n, const long* colptr, const int* rowind, const double* vals, int* status) {
    SparseMatrixStructure s;
    s.rowCount = n; s.columnCount = n; s.columnStarts = const_cast<long*>(colptr); s.rowIndices = const_cast<int*>(rowind);
    s.attributes = SparseAttributes_t(); s.attributes.kind = SparseSymmetric; s.attributes.triangle = SparseLowerTriangle;
    s.blockSize = 1;
    SparseMatrix_Double A; A.structure = s; A.data = const_cast<double*>(vals);
    SparseSymbolicFactorOptions so = _SparseDefaultSymbolicFactorOptions; so.reportError = nullptr;
    SparseNumericFactorOptions no = _SparseDefaultNumericFactorOptions_Double;
    Fac* F = new Fac;
    F->f = SparseFactor(SparseFactorizationCholesky, A, so, no);
    *status = (int)F->f.status; F->ok = (F->f.status == SparseStatusOK);
    return F;
}
void chol_solve(void* h, int n, double* b) {
    Fac* F = (Fac*)h; DenseVector_Double x; x.count = n; x.data = b;
    SparseSolve(F->f, x);
}
void chol_free(void* h) { Fac* F = (Fac*)h; SparseCleanup(F->f); delete F; }
}
