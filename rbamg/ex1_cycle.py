"""(Copy of the Example 1 tutorial code.) One V-cycle that counts its own work, used for every method.

Work unit (WU) = one product with the finest matrix.  Every sparse product adds
the nonzeros of the matrix it used to a global counter, so the cost of a method
is measured, not estimated.

Two savings are taken by every method that can take them:
  * a vector that is still exactly zero is not multiplied (on a coarse level the
    initial guess is zero, so the first sweep there is only a diagonal scaling);
  * with injection restriction only the C-rows of the residual are needed.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class Counter:
    work = 0


def mv(M, v):
    """Sparse product, charged to the work counter."""
    Counter.work += M.nnz
    return M @ v


class Level:
    """One level: the operator, the C/F splitting and the four blocks of A."""

    def __init__(self, A, C, F):
        self.A = sp.csr_array(A); self.C = C; self.F = F
        self.Aff = sp.csr_array(A[F][:, F]); self.Afc = sp.csr_array(A[F][:, C])
        self.Acf = sp.csr_array(A[C][:, F]); self.Acc = sp.csr_array(A[C][:, C])
        d = sp.csr_array(A).diagonal()
        self.dF = 1.0 / d[F]; self.dC = 1.0 / d[C]
        self.P = None                       # F-rows of the interpolation (C-rows are the identity)
        self.pre = 'FF'; self.post = ''     # relaxation before / after the coarse correction


class Hierarchy:
    def __init__(self, levels, A_coarse):
        self.levels = levels
        self.lu = spla.splu(sp.csc_array(A_coarse))
        self.lu_nnz = self.lu.L.nnz + self.lu.U.nnz
        self.nnz0 = levels[0].A.nnz if levels else A_coarse.nnz
        self.A_coarse = A_coarse

    def relax(self, lv, sweeps, bF, bC, xF, xC, zF, zC):
        """`sweeps` is a string: 'F' = sweep the F-points, 'C' = the C-points.
        zF / zC say whether xF / xC is still exactly zero (then skip the product)."""
        for s in sweeps:
            if s == 'F':
                r = bF.copy()
                if not zF: r = r - mv(lv.Aff, xF)
                if not zC: r = r - mv(lv.Afc, xC)
                xF = xF + lv.dF * r; zF = False
            else:
                r = bC.copy()
                if not zF: r = r - mv(lv.Acf, xF)
                if not zC: r = r - mv(lv.Acc, xC)
                xC = xC + lv.dC * r; zC = False
        return xF, xC, zF, zC

    def cycle(self, b, x=None, l=0):
        if l == len(self.levels):                       # coarsest grid: direct solve
            Counter.work += self.lu_nnz
            return self.lu.solve(b)
        lv = self.levels[l]
        bF, bC = b[lv.F], b[lv.C]
        if x is None:
            xF = np.zeros(len(lv.F)); xC = np.zeros(len(lv.C)); zF = zC = True
        else:
            xF = x[lv.F].copy(); xC = x[lv.C].copy(); zF = zC = False
        xF, xC, zF, zC = self.relax(lv, lv.pre, bF, bC, xF, xC, zF, zC)
        rc = bC.copy()                                  # injection: only the C-rows
        if not zF: rc = rc - mv(lv.Acf, xF)
        if not zC: rc = rc - mv(lv.Acc, xC)
        e = self.cycle(rc, None, l + 1)                 # solve the coarse problem
        xC = xC + e                                     # C-points: inject the correction
        xF = xF + mv(lv.P, e)                           # F-points: interpolate it
        xF, xC, _, _ = self.relax(lv, lv.post, bF, bC, xF, xC, False, False)
        out = np.empty(len(b)); out[lv.F] = xF; out[lv.C] = xC
        return out

    def solve(self, b, tol=1e-10, maxiter=300):
        """V-cycles from x = 0 until the relative residual is below tol.
        Returns (cycles, total work in WU, residual history)."""
        A = self.levels[0].A
        x = None; nb = np.linalg.norm(b); res = [1.0]; Counter.work = 0
        for _ in range(maxiter):
            x = self.cycle(b, x)
            res.append(np.linalg.norm(b - A @ x) / nb)
            if res[-1] < tol or not np.isfinite(res[-1]) or res[-1] > 1e8:
                break
        return len(res) - 1, Counter.work / self.nnz0, np.array(res)

    def operator_complexity(self):
        return (sum(lv.A.nnz for lv in self.levels) + self.A_coarse.nnz) / self.nnz0
