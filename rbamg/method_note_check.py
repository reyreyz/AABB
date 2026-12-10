import numpy as np, pyamg, scipy.sparse as sp
A = pyamg.gallery.poisson((12,12), format='csr').toarray(); n = len(A)
ml = pyamg.ruge_stuben_solver(sp.csr_matrix(A), max_levels=2, keep=True)
C = np.flatnonzero(ml.levels[0].splitting); F = np.setdiff1d(np.arange(n), C)
Q = np.eye(n)[:, F]; PE = ml.levels[0].P.toarray()
W = PE[F]                                       # P_0 = [I; W] in (C,F) blocks
def gs_M(order):                                # point GS in the given ordering, as a matrix in natural indices
    Ap = A[np.ix_(order, order)]; L = np.tril(Ap); M = np.zeros_like(A)
    M[np.ix_(order, order)] = np.linalg.inv(L); return M
Lff = np.tril(A[np.ix_(F, F)]); Mff = np.linalg.inv(Lff)
for name, order in (("C first", np.r_[C, F]), ("F first", np.r_[F, C])):
    M = gs_M(order)
    print(f"{name}: |Q^T M - M_ff Q^T| = {np.abs(Q.T @ M - Mff @ Q.T).max():.2e}")
# user's oblique dual Qbar_tau = [-W  I] (rows F) vs Q^T, with the twin sweep M = Q M_ff Q^T
Qbar = np.zeros((len(F), n)); Qbar[:, C] = -W; Qbar[:, F] = np.eye(len(F))
Mt = Q @ Mff @ Q.T
print(f"twin sweep: |Qbar_tau M - Q^T M| = {np.abs(Qbar @ Mt - Q.T @ Mt).max():.2e}")
Mfull = gs_M(np.r_[F, C])
print(f"full GS:    |Qbar_tau M - Q^T M| = {np.abs(Qbar @ Mfull - Q.T @ Mfull).max():.2e}")
# one flow step both ways
P1 = PE - Q @ Mff @ Q.T @ A @ PE
T = np.eye(n) - Mt @ A
P1u = PE + Q @ Qbar @ T @ PE
print(f"flow step, user form vs P - Q M_ff Q^T A P: {np.abs(P1 - P1u).max():.2e}")
