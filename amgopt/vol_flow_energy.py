"""Volume flow in the energy metric (tex/volflow.tex, footnote to Sec. 1 with H = A, and Sec. 8).
All volume operations act on H = A^{1/2} G (columns: A^{1/2} g_i), so K = G^T A G; the coarse space is still P = G E_C.
Compared with the Euclidean metric (H = G): flow, flow + exchanges, pivoted QR, QR + exchanges."""
import json, sys, time
import numpy as np
import scipy.linalg as sla
sys.argv = sys.argv[:1]
exec(open("vol_flow.py").read().replace('if __name__ == "__main__":', 'if False:'))
full = np.flatnonzero((ij[:, 0] % 2 == 1) & (ij[:, 1] % 2 == 1))
colour1 = {"rbgs": np.flatnonzero(ij.sum(1) % 2 == 0), "yline-zebra": np.flatnonzero(ij[:, 0] % 2 == 0)}

out = {}
for eps, sm, nc in [(1.0, "rbgs", 225), (1.0, "jacobi", 225), (0.01, "yline-zebra", 225), (1.0, "rbgs", 465), (0.01, "yline-zebra", 465)]:
    A, M, T, G = problem(eps, sm)
    wA, QA = np.linalg.eigh(A); Ah = (QA * np.sqrt(wA)) @ QA.T
    ref = full if nc == 225 else colour1[sm]
    res = {}
    for metric, H in (("euclidean", G), ("energy", Ah @ G)):
        t0 = time.time()
        C, Y, hist = flow(H, nc, steps=1500, eta=0.15); C = np.unique(C)
        rows = {"flow": C}
        if len(C) == nc:
            rows["flow + exchanges"] = exchanges(H, C)[0]
        piv = np.sort(sla.qr(H, pivoting=True, mode="r")[1][:nc]); rows["QR"] = piv
        rows["QR + exchanges"] = exchanges(H, piv)[0]
        r = {"flow distinct": int(len(C)), "flow minmax": hist[-1]["min_max_y"], "sec": round(time.time() - t0, 1)}
        for name, CC in rows.items():
            r[name] = {"overlap": int(len(np.intersect1d(CC, ref))), "logvol": float(logvol(H, CC)) if len(CC) == nc else None,
                       "normEA": normEA(A, G[:, CC], T)}
        res[metric] = r
        print(eps, sm, nc, metric, json.dumps({k: v for k, v in r.items()}), flush=True)
    out[f"eps={eps:g}, {sm}, nc={nc}"] = res
    json.dump(out, open("results/vol_flow_energy.json", "w"), indent=1)
