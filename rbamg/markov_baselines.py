"""Literature baselines for Markov chain stationary vectors, A x = 0 (A = I - P^T, 1^T A = 0):
  MLA  multilevel adaptive aggregation  (De Sterck, Manteuffel, McCormick, Nguyen, Ruge, SISC 2008)
  SAM  smoothed aggregation for Markov chains, with lumping (De Sterck, Manteuffel, McCormick, Miller, Pearson,
       Ruge, Sanders, SISC 2010)
Both are multiplicative: at the current iterate x, the scaled operator  Ab = A diag(x)  has right null vector 1;
P = diag(x) Q,  R = Q^T,  A_c = Q^T A diag(x) Q  (column sums stay zero), coarse guess 1_c, x <- P x_c.
Work rule (the same as for the twins): every nonzero touched counts, normalized by nnz(A); the per-cycle
re-assembly of the coarse operators (they depend on x) is charged to the cycle, with sparse products charged
by their flop count sum_k nnz(X[:,k]) nnz(Y[k,:])."""
import numpy as np, scipy.sparse as sp
from pyamg.aggregation import standard_aggregation


def csr(A): return sp.csr_matrix(A)


def flops(X, Y):
    X, Y = sp.csc_matrix(X), sp.csr_matrix(Y)
    return float(np.dot(np.diff(X.indptr), np.diff(Y.indptr)))


def strength(Ab, theta):
    """symmetrized strength on the scaled operator: j ~ i if -ab_ij >= theta max_k(-ab_ik) (either direction)"""
    B = csr(-Ab); B.setdiag(0); B.eliminate_zeros(); B.data[B.data < 0] = 0; B.eliminate_zeros()
    rows = np.repeat(np.arange(B.shape[0]), np.diff(B.indptr))
    mx = np.zeros(B.shape[0]); np.maximum.at(mx, rows, B.data)
    keep = B.data >= theta * mx[rows]
    S = sp.csr_matrix((np.ones(keep.sum()), (rows[keep], B.indices[keep])), shape=B.shape)
    S = csr(S + S.T); S.data[:] = 1
    return S


def coarse_solve(Ac):
    """stationary vector of the coarsest singular M-matrix (one equation replaced by the normalization)"""
    n = Ac.shape[0]; B = Ac.toarray(); B[0, :] = 1; b = np.zeros(n); b[0] = n
    return np.linalg.solve(B, b)


class Hierarchy:
    def __init__(self, A, method='MLA', theta=0.25, omega=0.7, nu=(1, 1), gamma=1, coarsest=100, freeze=None,
                 sa_omega=2 / 3):
        self.A0, self.method, self.theta, self.omega, self.nu, self.gamma = csr(A), method, theta, omega, nu, gamma
        self.coarsest, self.freeze, self.sa_omega = coarsest, freeze, sa_omega
        self.nnz0 = A.nnz; self.work = 0.0; self.aggs = {}; self.ncyc = 0

    def W(self, w): self.work += w / self.nnz0

    def relax(self, A, x, nu):
        d = A.diagonal()
        for _ in range(nu):
            x = x - self.omega * (A @ x) / d; self.W(A.nnz + 2 * len(x))
        return x

    def cycle_level(self, A, x, l):
        n = A.shape[0]
        x = self.relax(A, x, self.nu[0])
        x = np.maximum(x, 1e-300)
        Ab = csr(A @ sp.diags(x)); self.W(A.nnz)                                     # scaled operator
        key = l
        if self.freeze is not None and self.ncyc >= self.freeze and key in self.aggs and self.aggs[key][0] == n:
            Q = self.aggs[key][1]
        else:
            S = strength(Ab, self.theta); self.W(2 * Ab.nnz)
            Q = csr(standard_aggregation(sp.csr_array(S))[0]); self.aggs[key] = (n, Q)
        if self.method == 'SAM':                                                      # smoothed: Qb = (I - w Db^-1 Ab) Q
            db = Ab.diagonal(); Qb = csr(Q - self.sa_omega * sp.diags(1 / db) @ (Ab @ Q))
            Rb = csr(Q.T - self.sa_omega * (Q.T @ Ab) @ sp.diags(1 / db))          # R = Q^T (I - w Ab Db^-1): 1^T R = 1^T
            self.W(2 * flops(Ab, Q))                                              # keeps 1^T A_c = 0 (since 1^T Ab = 0)
            Pb = Qb
        else:
            Pb, Rb = Q, csr(Q.T)
        Ac = csr(Rb @ Ab @ Pb); self.W(flops(Ab, Pb) + flops(Rb, Ab @ Pb))
        if self.method == 'SAM':                                                      # lumping: M-matrix coarse op
            Ac = self._lump(Ac)
        nc = Ac.shape[0]
        if nc <= self.coarsest or nc >= 0.9 * n:
            xc = coarse_solve(Ac); self.W(nc * nc)
        else:
            xc = np.ones(nc)
            for _ in range(self.gamma): xc = self.cycle_level(Ac, xc, l + 1)
        xc = np.maximum(xc, 1e-300) if self.method == 'MLA' else xc
        x = x * (Pb @ xc); self.W(Pb.nnz + n)
        x = self.relax(A, x, self.nu[1])
        return x

    def _lump(self, Ac):
        """move positive off-diagonals to the diagonal; column sums (= 0) are preserved"""
        Ac = sp.coo_matrix(Ac); off = Ac.row != Ac.col; pos = off & (Ac.data > 0)
        if not pos.any(): return csr(Ac)
        add = np.zeros(Ac.shape[0]); np.add.at(add, Ac.col[pos], Ac.data[pos])
        keep = ~pos
        B = sp.csr_matrix((Ac.data[keep], (Ac.row[keep], Ac.col[keep])), shape=Ac.shape)
        return csr(B + sp.diags(add))

    def cycle(self, x):
        x = self.cycle_level(self.A0, x, 0); self.ncyc += 1
        return x / x.sum()


def solve(A, method='MLA', gamma=1, tol=1e-10, maxit=200, **kw):
    H = Hierarchy(A, method, gamma=gamma, **kw)
    x = np.random.default_rng(0).random(A.shape[0]) + 0.5; x /= x.sum()
    r0 = np.linalg.norm(A @ x, 1); res, wus = [1.0], [0.0]
    for k in range(maxit):
        x = H.cycle(x); r = np.linalg.norm(A @ x, 1) / r0; res.append(r); wus.append(H.work)
        if r < tol or not np.isfinite(r): break
    return x, res, wus


class Frozen:
    """SAM / MLA hierarchy frozen after `freeze` multiplicative cycles at the iterate x_f, then used as a fixed
    additive V-cycle on A x = 0: P_l = diag(x_f,l) Pb_l, R_l = Rb_l, A_{l+1} = R_l A_l P_l (the strongest
    cost baseline: no per-cycle re-assembly).  Coarsest level: least-squares solve of the singular system."""
    def __init__(self, A, x, method='SAM', theta=0.25, omega=0.7, sa_omega=2 / 3, coarsest=100, nu=(1, 1)):
        self.levels, self.omega, self.nu = [], omega, nu; self.nnz0 = A.nnz; self.work = 0.0
        A = csr(A)
        while A.shape[0] > coarsest:
            Ab = csr(A @ sp.diags(np.maximum(x, 1e-300)))
            Q = csr(standard_aggregation(sp.csr_array(strength(Ab, theta)))[0])
            if method == 'SAM':
                db = Ab.diagonal(); Pb = csr(Q - sa_omega * sp.diags(1 / db) @ (Ab @ Q))
                Rb = csr(Q.T - sa_omega * (Q.T @ Ab) @ sp.diags(1 / db))
            else: Pb, Rb = Q, csr(Q.T)
            P = csr(sp.diags(x) @ Pb); Ac = csr(Rb @ A @ P)
            if Ac.shape[0] >= 0.9 * A.shape[0]: break
            self.levels.append((A, P, Rb)); A = Ac; x = np.ones(Ac.shape[0])
        self.Ac = A.toarray(); self.Acp = np.linalg.pinv(self.Ac)

    def W(self, w): self.work += w / self.nnz0

    def vcycle(self, l, b, x):
        if l == len(self.levels):
            self.W(self.Ac.size); return self.Acp @ b
        A, P, R = self.levels[l]; d = A.diagonal()
        for _ in range(self.nu[0]): x = x + self.omega * (b - A @ x) / d; self.W(A.nnz + 2 * len(x))
        r = b - A @ x; self.W(A.nnz + len(x))
        rc = R @ r; self.W(R.nnz)
        e = self.vcycle(l + 1, rc, np.zeros(R.shape[0]))
        x = x + P @ e; self.W(P.nnz + len(x))
        for _ in range(self.nu[1]): x = x + self.omega * (b - A @ x) / d; self.W(A.nnz + 2 * len(x))
        return x


def solve_frozen(A, method='SAM', freeze=3, tol=1e-10, maxit=200, **kw):
    """`freeze` multiplicative cycles (charged), then the frozen additive V-cycle (charged per cycle; its one-time
    assembly is not charged, as for the twins)"""
    H = Hierarchy(A, method, gamma=1, freeze=None, **kw)
    x = np.random.default_rng(0).random(A.shape[0]) + 0.5; x /= x.sum()
    r0 = np.linalg.norm(A @ x, 1); res, wus = [1.0], [0.0]
    for _ in range(freeze):
        x = H.cycle(x); res.append(np.linalg.norm(A @ x, 1) / r0); wus.append(H.work)
    F = Frozen(A, x, method); F.work = H.work * A.nnz / F.nnz0; b = np.zeros(A.shape[0])
    for k in range(maxit - freeze):
        x = F.vcycle(0, b, x); x /= x.sum(); res.append(np.linalg.norm(A @ x, 1) / r0); wus.append(F.work)
        if res[-1] < tol or not np.isfinite(res[-1]): break
    return x, res, wus
