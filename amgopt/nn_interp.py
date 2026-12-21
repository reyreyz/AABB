"""Nearest-neighbour energy-minimising interpolation on a chart C (sparse KKT):
min sum_j p_j^T A p_j,  p_j(c_j) = 1,  p_j = 0 on other C and outside |i - c_j|_inf <= 1,  sum_j P_ij = 1 on every F row that has a C neighbour."""
import numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as spla


def nn_pattern(ij, C, n):
    isC = np.zeros(n, bool); isC[C] = True
    rows, cols = [], []
    for j, c in enumerate(C):
        S = np.flatnonzero((np.abs(ij - ij[c]).max(1) <= 1) & ~isC)
        rows += S.tolist(); cols += [j] * len(S)
    return np.array(rows, int), np.array(cols, int), isC


def nn_interp(A, ij, C):
    n = A.shape[0]; C = np.asarray(C)
    rows, cols, isC = nn_pattern(ij, C, n); m = len(rows)
    blocks, ptr = [], 0
    for j in range(len(C)):                                         # block-diagonal Hessian, blocks A_{S_j S_j}
        k = np.count_nonzero(cols == j); S = rows[ptr:ptr + k]; blocks.append(sp.csr_matrix(A[np.ix_(S, S)])); ptr += k
    H = sp.block_diag(blocks, format="csr") if m else sp.csr_matrix((0, 0))
    b = A[rows, C[cols]]
    Fr, inv = np.unique(rows, return_inverse=True)
    B = sp.csr_matrix((np.ones(m), (inv, np.arange(m))), shape=(len(Fr), m))
    K = sp.bmat([[2 * H, B.T], [B, None]], format="csc")
    x = spla.spsolve(K, np.concatenate([-2 * b, np.ones(len(Fr))]))[:m]
    P = np.zeros((n, len(C))); P[C, np.arange(len(C))] = 1; P[rows, cols] = x
    return P, int((~isC).sum() - len(Fr))                           # P, number of orphan F points
