"""Volume flow on P = G Y followed by exact column exchanges, compared with pivoted QR (+ exchanges). grassmann.tex, test 16."""
import sys, json, numpy as np, scipy.linalg as sla
sys.argv = sys.argv[:1]
exec(open("vol_flow.py").read().replace('if __name__ == "__main__":', 'if False:'))
refs = {225: np.flatnonzero((ij[:, 0] % 2 == 1) & (ij[:, 1] % 2 == 1)), 481: np.flatnonzero(ij.sum(1) % 2 == 0), 496: np.flatnonzero(ij[:, 0] % 2 == 0)}
out = {}
for eps, sm, nc in [(1.0, "rbgs", 225), (1.0, "rbgs", 481), (1.0, "jacobi", 225), (0.01, "yline-zebra", 496), (0.01, "yline-zebra", 225)]:
    A, M, T, G = problem(eps, sm); ref = refs[nc]
    C, Y, hist = flow(G, nc, steps=1500, eta=0.15)
    Cu = np.unique(C)
    if len(Cu) < nc:                                              # fill collisions with QR pivots of the residual
        Q = np.linalg.qr(G[:, Cu])[0]; R = G - Q @ (Q.T @ G); R[:, Cu] = 0
        Cu = np.r_[Cu, sla.qr(R, pivoting=True, mode="r")[1][:nc - len(Cu)]]
    Cf, nf = exchanges(G, Cu)
    piv = sla.qr(G, pivoting=True, mode="r")[1][:nc]; Cq, nq = exchanges(G, piv)
    rec = {"distinct_flow": int(len(np.unique(C))),
           "flow": [int(len(np.intersect1d(Cu, ref))), round(logvol(G, np.sort(Cu)), 2)],
           "flow+exch": [int(len(np.intersect1d(Cf, ref))), round(logvol(G, Cf), 2), nf],
           "qr": [int(len(np.intersect1d(piv, ref))), round(logvol(G, piv), 2)],
           "qr+exch": [int(len(np.intersect1d(Cq, ref))), round(logvol(G, Cq), 2), nq],
           "classical": [nc, round(logvol(G, ref), 2)]}
    out[f"eps={eps:g}, {sm}, nc={nc}"] = rec; print(f"eps={eps:g} {sm} nc={nc} [overlap, logvol, swaps]:", rec, flush=True)
json.dump(out, open("results/vol_flow_exchanges.json", "w"), indent=1)
