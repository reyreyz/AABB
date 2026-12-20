"""Chart found by the flow itself (grassmann.tex, test 15): Riccati phase (power step on T T* + exchanges every
iteration) from the standard chart with bilinear X, then the hybrid flow (exchanges every iteration)."""
import json, sys
import numpy as np
import scipy.linalg as sla
sys.argv, _a = sys.argv[:1], sys.argv
import joint_cf_flow as J
sys.argv = _a
epss = [float(e) for e in _a[1:]] or [1.0, 0.1, 0.01, 0.001]
try:
    out = json.load(open("results/riccati_chart.json"))
except FileNotFoundError:
    out = {}
for eps in epss:
    A, M0, Pb, Dd = J.setup(eps); n, nc = Pb.shape
    Cstd = np.array([np.flatnonzero(Pb[:, j] == 1.0)[0] for j in range(nc)])
    Mbar = M0 + M0.T - M0 @ A @ M0.T                              # reference only (not used by the flow)
    mu, Vall = sla.eigh(A, np.linalg.inv(Mbar)); Vs = np.linalg.qr(Vall[:, :nc])[0]
    Cref, _ = J.maxvol(Vs, sla.qr(Vs.T, pivoting=True, mode="r")[1][:nc])
    r = J.run_dense(eps, Cstd, Pb, power=300, iters=400, polish=200, lam=(1e-4, 1e-1), every=1, ncand=40,
                    max_sw=5, ref_C=Cref)
    r["ref_overlap_final"] = int(len(np.intersect1d(r["C"], Cref)))
    out[f"eps{eps:g}"] = r
    print(f"eps={eps:g} c12={r['c12']:.3f} rho={r['rho']:.3f} |E|_A={r['normEA']:.3f} swaps={r['swaps']} "
          f"nnz={r['nnzX']} {r['time']:.0f}s  chart: {r['chart_hist'][:3]} ... {r['chart_hist'][-3:]}", flush=True)
    json.dump(out, open("results/riccati_chart.json", "w"), indent=1)
