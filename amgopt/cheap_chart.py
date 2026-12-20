"""Chart without eigenvectors (grassmann.tex, test 15).

U_m = span (T T*)^m Z  (block power iteration, Z random n x nc, re-orthonormalised each step):
the dominant invariant subspace of T T* = 1 - Mbar A is U_star, so U_m -> U_star at the rate (1-mu_{nc+1})/(1-mu_nc) per step.
Chart = maxvol(U_m);  then the sparse flow in that fixed chart, and the hybrid flow from it.
"""
import json, sys
import numpy as np
import scipy.linalg as sla
sys.argv, _a = sys.argv[:1], sys.argv
import joint_cf_flow as J
sys.argv = _a

out = {}
for eps in [0.1, 0.01]:
    A, M0, Pb, Dd = J.setup(eps); n, nc = Pb.shape
    I = np.eye(n); T, Ts = I - M0 @ A, I - M0.T @ A                # T, its A-adjoint T*
    Mbar = M0 + M0.T - M0 @ A @ M0.T
    mu, Vall = sla.eigh(A, np.linalg.inv(Mbar)); Vs = np.linalg.qr(Vall[:, :nc])[0]
    rng = np.random.default_rng(0)
    Z = np.linalg.qr(rng.standard_normal((n, nc)))[0]
    o = {"rate_bound": float((1 - mu[nc]) / (1 - mu[nc - 1]))}
    m_done = 0
    for m in (3, 10, 30):
        for _ in range(m - m_done):
            Z = np.linalg.qr(T @ (Ts @ Z))[0]                    # one power step on T T*
        m_done = m
        cosang = np.linalg.svd(Vs.T @ Z, compute_uv=False)        # cos of angles to U_star
        C, P = J.maxvol(Z, sla.qr(Z.T, pivoting=True, mode="r")[1][:nc])
        r = J.run_dense(eps, C, P, iters=0, polish=600, swaps=False)
        rec = {"sin_max_to_Ustar": float(np.sqrt(max(0.0, 1 - cosang.min() ** 2))),
               "rms_sin": float(np.sqrt(np.mean(1 - cosang ** 2))),
               "range_m": J.dense_measures(A, P, M0), "fixed": {k: r[k] for k in ("c12", "rho", "normEA", "nnzX")}}
        if m == 10:
            h = J.run_dense(eps, C, P, iters=400, polish=200, lam=(1e-4, 1e-1))
            rec["hybrid"] = {k: h[k] for k in ("c12", "rho", "normEA", "nnzX", "swaps")}
        o[f"m{m}"] = rec
        print(eps, m, json.dumps(rec), flush=True)
    out[f"eps{eps:g}"] = o
    json.dump(out, open("results/cheap_chart.json", "w"), indent=1)
