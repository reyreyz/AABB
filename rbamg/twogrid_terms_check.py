"""Check of twogrid_terms.py: rho(X_a) against rho of the dense two-grid operator (I - Pi(P'_{2a}, R)) T^{2a}, T = I - Q M Q^T A."""
import numpy as np, scipy.sparse as sp, twogrid as TG, emap_problems as PP
from twogrid_terms_lib import Mdense
for lab, g, kw in [PP.FAMILIES['F1 aniso'][4], PP.FAMILIES['F3 convdiff'][4]]:
    A = sp.csr_matrix(g(12, **kw))
    for meth in ('RS', 'SA', 'AIR'):
        ml = TG.ml_E(A, meth); Q, P0, R0, _ = TG.complement(A, meth, ml, 'cf' if meth in ('RS', 'AIR') else 'r0')
        if meth in ('RS', 'AIR'): P0, R0 = sp.csr_matrix(ml.levels[0].P), sp.csr_matrix(ml.levels[0].R)
        Ad, Qd, P0d, R0d = A.toarray(), Q.toarray(), P0.toarray(), R0.toarray(); n, nf = Qd.shape
        AQ = Qd.T @ Ad @ Qd; M = Mdense(AQ); K = np.eye(nf) - M @ AQ; G = -M @ (Qd.T @ Ad @ P0d); T = np.eye(n) - Qd @ M @ Qd.T @ Ad
        r = lambda E: max(abs(np.linalg.eigvals(E)))
        for p in (2, 4):
            Y = sum(np.linalg.matrix_power(K, j) @ G for j in range(p)); Pp = P0d + Qd @ Y
            E = (np.eye(n) - Pp @ np.linalg.solve(R0d @ Ad @ Pp, R0d @ Ad)) @ np.linalg.matrix_power(T, p)
            X = np.linalg.matrix_power(K, p) @ (np.eye(nf) - Y @ np.linalg.solve(R0d @ Ad @ Pp, R0d @ Ad @ Qd))
            E0 = (np.eye(n) - P0d @ np.linalg.solve(R0d @ Ad @ P0d, R0d @ Ad)) @ np.linalg.matrix_power(T, p)
            X0 = np.linalg.matrix_power(K, p) - Y @ np.linalg.solve(R0d @ Ad @ P0d, R0d @ Ad @ Qd)
            print(f"{lab:18s} {meth:3s} p={p}: rho(E_a)={r(E):.6e} rho(X_a)={r(X):.6e} | rho(E_0)={r(E0):.6e} rho(X_0)={r(X0):.6e}")
