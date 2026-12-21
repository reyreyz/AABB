"""Maxvol as the k -> infinity limit of the volume criterion for G^k (tex/volflow.tex, Sec. 8).

Volumes in the A-metric. G = T T* is A-self-adjoint: G = W L W^T A, W^T A W = 1, L = diag(lambda) descending.
Then A^{1/2} G^k = (A^{1/2} W) L^k (A W)^T with A^{1/2} W orthogonal, so the A-volume of the columns G^k e_c, c in C,
equals the volume of the columns of  N_k = L^k (A W)^T  (n x n, rows graded by lambda^k).  Writing Z = (A W)_C^T split
into the top n_c rows and the rest:
  Phi_k(C) = k log det L_top + log|det Z_top| + 1/2 log det(1 + Q Q^T),  Q = L_top^{-k} Z_top^{-1}... (see note).
k -> inf: Phi_k - k log det L_top -> log |det (A U*)_C|, i.e. maxvol on the rows of A U*.
Charts: C_k = pivoted QR of N_k (row-graded, rows sorted, stable), k = 1 .. 1024 and k = inf (rows of (A U*)^T only)."""
import json, sys
import numpy as np
import scipy.linalg as sla
sys.argv = sys.argv[:1]
exec(open("vol_flow.py").read().replace('if __name__ == "__main__":', 'if False:'))
full = np.flatnonzero((ij[:, 0] % 2 == 1) & (ij[:, 1] % 2 == 1))


def maxvol_sq(V, C, tol=1e-8, maxit=5000):
    C = np.array(C)
    for _ in range(maxit):
        B = V @ np.linalg.inv(V[C])
        i, j = np.unravel_index(np.argmax(np.abs(B)), B.shape)
        if abs(B[i, j]) <= 1 + tol: break
        C[j] = i
    return np.sort(C)


def phi_parts(Z, lam, C, nc, k):
    """log|det Z_top(C)| and the correction 1/2 log det(1 + Q Q^T), Q_ab = (lam_b/lam_a)^k (Z_top^{-1} Z_rest)_ab."""
    Zt, Zr = Z[:nc][:, C], Z[nc:][:, C]                    # rows = eigen-index, cols = chart points
    s, ld = np.linalg.slogdet(Zt)
    if s == 0: return -np.inf, np.nan
    Xi = np.linalg.solve(Zt.T, Zr.T).T                     # Zr Zt^{-1}:  (n-nc) x nc,  Plucker ratios
    if k == np.inf: return ld, 0.0
    w = (lam[nc:, None] / lam[None, :nc]) ** k            # (n-nc) x nc
    Q = w * Xi
    return ld, 0.5 * np.linalg.slogdet(np.eye(nc) + Q.T @ Q)[1]


out = {}
for eps, sm in [(1.0, "rbgs"), (0.01, "yline-zebra"), (1.0, "jacobi")]:
    A, M, T, G = problem(eps, sm); nc = 225
    Mbar = M + M.T - M @ A @ M.T
    mu, W = sla.eigh(A, np.linalg.inv(Mbar))
    lam = np.clip(1 - mu, 1e-300, None)
    W = W / np.sqrt(np.sum(W * (A @ W), 0))                  # A-orthonormal eigenvectors of G
    Z = (A @ W).T                                           # rows: eigen-index (descending lambda), cols: points
    rec = {"lambda_nc": float(lam[nc - 1]), "lambda_nc+1": float(lam[nc]), "gap ratio": float(lam[nc] / lam[nc - 1])}
    charts = {}
    for k in (1, 2, 4, 16, 64, 256, 1024, np.inf):
        Nk = Z[:nc] if k == np.inf else (lam[:, None] ** k) * Z
        C = np.sort(sla.qr(Nk, pivoting=True, mode="r")[1][:nc])
        if k == np.inf:
            C = maxvol_sq(np.linalg.qr(Z[:nc].T)[0], C)        # maxvol on rows of A U*
        charts[str(k)] = C
    charts["full"] = full
    charts["maxvol(U*)"] = maxvol_sq(np.linalg.qr(W[:, :nc])[0], sla.qr(W[:, :nc].T, pivoting=True, mode="r")[1][:nc])
    for name, C in charts.items():
        r = {"overlap_full": int(len(np.intersect1d(C, full))), "overlap_k1": int(len(np.intersect1d(C, charts["1"]))),
             "overlap_inf": int(len(np.intersect1d(C, charts["inf"]))), "normEA(P=GE_C)": normEA(A, G[:, C], T)}
        for kk in (1, 4, 64, np.inf):
            ld, corr = phi_parts(Z, lam, C, nc, kk)
            r[f"k={kk}: log|det Z_top|, correction"] = [float(ld), float(corr)]
        rec[f"chart {name}"] = r
        print(eps, sm, name, r, flush=True)
    out[f"eps={eps:g}, {sm}"] = rec
    print(eps, sm, {k: v for k, v in rec.items() if not k.startswith("chart")}, flush=True)
json.dump(out, open("results/maxvol_limit.json", "w"), indent=1)
