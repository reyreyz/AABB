"""Nearest-neighbour energy-minimising interpolation on a chart C:
min sum_j p_j^T A p_j,  p_j(c_j) = 1,  p_j = 0 on other C and outside |i - c_j|_inf <= 1,  sum_j P_ij = 1 on every F row that has a C neighbour."""
import numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as spla


def nn_interp(A, ij, C):
    n = A.shape[0]; isC = np.zeros(n, bool); isC[C] = True
    rows, cols = [], []
    for j, c in enumerate(C):
        S = np.flatnonzero((np.abs(ij - ij[c]).max(1) <= 1) & ~isC)
        rows += S.tolist(); cols += [j] * len(S)
    rows, cols = np.array(rows, int), np.array(cols, int); m = len(rows)
    same = cols[:, None] == cols[None, :]
    H = np.where(same, A[np.ix_(rows, rows)], 0.0)                 # block-diagonal Hessian, blocks A_{S_j S_j}
    b = A[rows, C[cols]]                                            # A_{S_j, c_j}
    Fr = np.unique(rows); B = (rows[None, :] == Fr[:, None]).astype(float)   # row-sum constraints
    K = np.block([[2 * H, B.T], [B, np.zeros((len(Fr), len(Fr)))]])
    x = np.linalg.solve(K, np.concatenate([-2 * b, np.ones(len(Fr))]))[:m]
    P = np.zeros((n, len(C))); P[C, np.arange(len(C))] = 1; P[rows, cols] = x
    return P, int((~isC).sum() - len(Fr))                           # P, number of orphan F points
