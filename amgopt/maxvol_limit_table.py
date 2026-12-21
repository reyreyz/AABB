"""Table for tex/volflow.tex, Appendix D: the volume of G^k against its maximum-volume truncation (A-metric, n_c = 225).
For each chart: Phi_1 (direct), log|det (A U*)_C|, and the correction delta_k = Phi_k - k log det L_top - log|det (A U*)_C|
= 1/2 log det(1 + Q Q^T), Q_ab = (lambda_b / lambda_a)^k Xi_ab  (8.3); delta_1 is also obtained directly."""
import json, sys
import numpy as np
import scipy.linalg as sla
sys.argv = sys.argv[:1]
exec(open("maxvol_limit.py").read().split("\nout = {}")[0])

out = {}
for eps, sm in [(1.0, "rbgs"), (0.01, "yline-zebra"), (1.0, "jacobi")]:
    A, M, T, G = problem(eps, sm); nc = 225
    Mbar = M + M.T - M @ A @ M.T
    mu, W = sla.eigh(A, np.linalg.inv(Mbar)); lam = np.clip(1 - mu, 1e-300, None)
    W = W / np.sqrt(np.sum(W * (A @ W), 0)); Z = (A @ W).T
    wA, QA = np.linalg.eigh(A); H = ((QA * np.sqrt(wA)) @ QA.T) @ G          # A^{1/2} G
    charts = {"QR of A^1/2 G": np.sort(sla.qr(H, pivoting=True, mode="r")[1][:nc]),
              "maxvol(A U*)": maxvol_sq(np.linalg.qr(Z[:nc].T)[0], sla.qr(Z[:nc], pivoting=True, mode="r")[1][:nc]),
              "maxvol(U*)": maxvol_sq(np.linalg.qr(W[:, :nc])[0], sla.qr(W[:, :nc].T, pivoting=True, mode="r")[1][:nc]),
              "full coarsening": full}
    ldl = float(np.sum(np.log(lam[:nc])))
    rec = {"gap": float(lam[nc] / lam[nc - 1])}
    for name, C in charts.items():
        phi1 = float(0.5 * np.linalg.slogdet(H[:, C].T @ H[:, C])[1])
        ld = float(np.linalg.slogdet(Z[:nc][:, C])[1])
        r = {"overlap_full": int(len(np.intersect1d(C, full))), "Phi1": phi1, "logdetZtop": ld,
             "delta1_direct": phi1 - ldl - ld, "normEA": normEA(A, G[:, C], T)}
        for k in (4, 64):
            r[f"delta{k}"] = float(phi_parts(Z, lam, C, nc, k)[1]) if ld > -300 else None
        rec[name] = r
        print(eps, sm, name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    out[f"eps={eps:g}, {sm}"] = rec
json.dump(out, open("results/maxvol_limit_table.json", "w"), indent=1)
