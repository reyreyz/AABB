"""Example 2, two-level: S (E^S = (Pi_R T Pi_R)^k) against the local twin in the injection basis [P0 Q0]:
k F-Jacobi sweeps (weight omega), coarse correction with P' = [I; W_k], W_k = sum_{l<k} K^l H, restriction R-hat of Example 2."""
import numpy as np, scipy.sparse as sp
import sparse_problems as spp
from robust_n import greedy_f_points
from flows import cd as cdflow
for name, A in (("shear Pe 20", spp.cd(31, spp.SHEAR, spp.eps_for_peclet(31, spp.SHEAR, 20, "2", False), "centered")),
                ("const Pe 20", cdflow(31, "const", 20)[0])):
    A = sp.csr_matrix(A); isF = greedy_f_points(A, 0.3); Ad = A.toarray(); n = len(Ad); d = np.diag(Ad)
    F, C = np.nonzero(isF)[0], np.nonzero(~isF)[0]; nc, nf = len(C), len(F)
    Aff, Afc, Acf = Ad[np.ix_(F, F)], Ad[np.ix_(F, C)], Ad[np.ix_(C, F)]; Dfi = np.diag(1 / np.diag(Aff)); G = np.eye(nf) - Dfi @ Aff
    Rh = np.zeros((nc, n)); Rh[np.arange(nc), C] = 1; Rh[:, F] = -Acf @ (np.eye(nf) + G + G @ G) @ Dfi
    P0 = np.zeros((n, nc)); P0[C, np.arange(nc)] = 1; Q0 = np.zeros((n, nf)); Q0[F, np.arange(nf)] = 1
    Pi = np.eye(n) - P0 @ np.linalg.solve(Rh @ Ad @ P0, Rh @ Ad)
    for w, k in ((0.9, 2), (0.7, 4)):
        T = np.eye(n) - np.diag(w / d) @ Ad; ES = np.linalg.matrix_power(Pi @ T @ Pi, k)
        K = np.eye(nf) - w * Dfi @ Aff; H = -w * Dfi @ Afc; Wk = sum(np.linalg.matrix_power(K, l) @ H for l in range(k))
        Pp = P0 + Q0 @ Wk; TF = np.eye(n) - Q0 @ (w * Dfi) @ Q0.T @ Ad
        Eloc = (np.eye(n) - Pp @ np.linalg.solve(Rh @ Ad @ Pp, Rh @ Ad)) @ np.linalg.matrix_power(TF, k)
        r = lambda E: max(abs(np.linalg.eigvals(E)))
        print(f"{name} w={w} k={k}: rho(E^S)={r(ES):.4f} rho(local twin)={r(Eloc):.4f} (1-w)^k={(1-w)**k:.4f} rho(K)^k={r(K)**k:.4f}"
              f"  ||E^S-Eloc||/||E^S||={np.linalg.norm(ES - Eloc) / np.linalg.norm(ES):.1e}")
