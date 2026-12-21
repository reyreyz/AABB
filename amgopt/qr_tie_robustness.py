"""Robustness of the pivoted-QR chart of G to rounding-level perturbations (ties of a symmetric problem).
G -> G (1 + eta N), N Gaussian entrywise, eta = 1e-15 .. 1e-9; overlap with full coarsening and ||E||_A (P = G E_C)."""
import json, sys
import numpy as np
import scipy.linalg as sla
sys.argv = sys.argv[:1]
exec(open("vol_flow.py").read().replace('if __name__ == "__main__":', 'if False:'))
full = np.flatnonzero((ij[:, 0] % 2 == 1) & (ij[:, 1] % 2 == 1))
out = {}
for eps, sm in [(1.0, "rbgs"), (0.01, "yline-zebra")]:
    A, M, T, G = problem(eps, sm)
    rec = {}
    for eta in (0.0, 1e-15, 1e-13, 1e-11, 1e-9):
        rows = []
        for seed in range(4 if eta > 0 else 1):
            Gp = G * (1 + eta * np.random.default_rng(seed).standard_normal(G.shape))
            piv = np.sort(sla.qr(Gp, pivoting=True, mode="r")[1][:225])
            Ce, nsw = exchanges(G, piv)
            rows.append([int(len(np.intersect1d(piv, full))), round(normEA(A, G[:, piv], T), 4),
                         int(len(np.intersect1d(Ce, full))), round(normEA(A, G[:, Ce], T), 4)])
        rec[f"eta={eta:g}"] = rows
        print(eps, sm, eta, "[QR overlap, E, QR+exch overlap, E]:", rows, flush=True)
    out[f"eps={eps:g}, {sm}"] = rec
json.dump(out, open("results/qr_tie_robustness.json", "w"), indent=1)
