"""Dense two-grid check of the Petrov-Galerkin twin (untruncated F-Jacobi construction, GHG smoothing), m = 31:
rho(E), ||E^j||_2 and ||A_c - S||/||S|| for the injection twin (k=2) and PG twins k = 0, 1, 2.  Output: results_twin_robust_pg_twogrid.txt"""
import numpy as np, scipy.sparse as sp, warnings; warnings.filterwarnings('ignore')
from twin_amg_problems import ROBUST
from pyamg.classical.split import RS
from pyamg.strength import classical_strength_of_connection as soc
from pyamg.classical.interpolate import direct_interpolation as di
for prob in ('recirculating', 'centred const Pe4'):
    A = ROBUST[prob](31).toarray(); n = len(A); As = sp.csr_matrix(A)
    S = soc(As, 0.25, norm='min'); spl = RS(S, second_pass=True); C, F = np.flatnonzero(spl), np.flatnonzero(spl == 0); nc = len(C)
    P0 = di(As, S, spl).toarray()                                         # P_0 = [W_0; I]
    R0 = di(sp.csr_matrix(A.T), soc(sp.csr_matrix(A.T), 0.25, norm='min'), spl).toarray().T   # R_0 = [Z_0^T I]
    I = np.eye(n); QF = I[:, F]; D = np.diag(1 / np.diag(A)[F])
    TQ = I - QF @ D @ QF.T @ A                                            # T_Q = I - Q M_FF Q^T A
    TL = I - A @ QF @ D @ QF.T                                            # left twin: R' = R_0 (I - A Q M_FF Q^T)^k
    def gs(idx):                                                          # forward GS on idx: I - Q (D+L)_II^{-1} Q^T A
        Q = I[:, idx]; return I - Q @ np.linalg.solve(np.tril(A[np.ix_(idx, idx)]), Q.T @ A)
    Tpre = gs(F) @ gs(C) @ gs(F)                                          # GHG
    Sch = A[np.ix_(C, C)] - A[np.ix_(C, F)] @ np.linalg.solve(A[np.ix_(F, F)], A[np.ix_(F, C)])
    print(prob, ' n=%d nc=%d' % (n, nc))
    for lab, kr, kp, post in (('inj  k2', None, 2, False), ('PG   k0', 0, 0, True), ('PG   k1', 1, 1, True), ('PG   k2', 2, 2, True)):
        Pp = np.linalg.matrix_power(TQ, kp) @ P0                          # P' = T_Q^k P_0
        Rp = I[C] if kr is None else R0 @ np.linalg.matrix_power(TL, kr)  # injection [0 I] or R'
        Ac = Rp @ A @ Pp                                                  # A_c = R' A P'
        K = I - Pp @ np.linalg.solve(Ac, Rp @ A)                          # coarse correction
        E = (Tpre @ K @ Tpre) if post else (K @ Tpre)
        rho = max(abs(np.linalg.eigvals(E)))
        nrm = [np.linalg.norm(np.linalg.matrix_power(E, j), 2) for j in (1, 2, 4)]
        print('  %s  rho(E)=%.3f  ||E||=%.2f ||E^2||=%.3f ||E^4||=%.4f   ||A_c-S||/||S||=%.1e'
              % (lab, rho, *nrm, np.linalg.norm(Ac - Sch, 2) / np.linalg.norm(Sch, 2)), flush=True)
