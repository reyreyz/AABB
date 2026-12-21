"""Pivoted-QR chart (greedy volume) for metrics H = A^s, s = 1, 1/2, 0, -1/2, -1  (volume of the columns A^{s/2} g_i).
n_c = 225; ||E||_A with P = G E_C; overlap with full coarsening."""
import json, sys
import numpy as np
import scipy.linalg as sla
sys.argv = sys.argv[:1]
exec(open("vol_flow.py").read().replace('if __name__ == "__main__":', 'if False:'))
full = np.flatnonzero((ij[:, 0] % 2 == 1) & (ij[:, 1] % 2 == 1))
out = {}
for eps, sm in [(1.0, "rbgs"), (1.0, "jacobi"), (0.01, "yline-zebra")]:
    A, M, T, G = problem(eps, sm)
    wA, QA = np.linalg.eigh(A)
    rec = {}
    for s in (1.0, 0.5, 0.0, -0.5, -1.0):
        H = ((QA * wA ** (s / 2)) @ QA.T) @ G
        piv = np.sort(sla.qr(H, pivoting=True, mode="r")[1][:225])
        Ce, nsw = exchanges(H, piv)
        rec[f"s={s:g}"] = {"QR": [int(len(np.intersect1d(piv, full))), normEA(A, G[:, piv], T)],
                           "QR+exch": [int(len(np.intersect1d(Ce, full))), normEA(A, G[:, Ce], T), nsw]}
        print(eps, sm, s, rec[f"s={s:g}"], flush=True)
    out[f"eps={eps:g}, {sm}"] = rec
json.dump(out, open("results/vol_metric_scan.json", "w"), indent=1)
