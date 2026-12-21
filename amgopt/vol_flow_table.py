"""Numbers for tex/volflow.tex, Appendix B.  Table 1: n_c = rank T (coloured smoothers).  Table 2: n_c = 225."""
import json, sys
import numpy as np
import scipy.linalg as sla
sys.argv = sys.argv[:1]
exec(open("vol_flow.py").read().replace('if __name__ == "__main__":', 'if False:'))


def stab(G, C):
    """max_{i not in C} B_ji (flow stability (4.7)) and max rho_ji (exchange stability (3.5))."""
    W = G[:, C]; Si = np.linalg.inv(W.T @ W); B = Si @ (W.T @ G)
    r2 = np.maximum(np.sum(G * G, 0) - np.sum((W.T @ G) * B, 0), 0)
    rho2 = np.outer(np.diag(Si), r2) + B ** 2
    mask = np.ones_like(B, bool); mask[:, C] = False
    return float(B[mask].max()), float(np.sqrt(rho2[mask].max()))


full = np.flatnonzero((ij[:, 0] % 2 == 1) & (ij[:, 1] % 2 == 1))
colour1 = {"rbgs": np.flatnonzero(ij.sum(1) % 2 == 0), "yline-zebra": np.flatnonzero(ij[:, 0] % 2 == 0)}
out = {"table1": {}, "table2": {}}
rng = np.random.default_rng(0)
for eps, sm in [(1.0, "rbgs"), (0.01, "yline-zebra")]:
    A, M, T, G = problem(eps, sm)
    s = np.linalg.svd(T, compute_uv=False); rT = int(np.sum(s > 1e-10 * s[0]))
    c2 = np.setdiff1d(np.arange(n), colour1[sm])
    C, Y, hist = flow(G, rT, steps=1500, eta=0.15); C = np.unique(C)
    piv = np.sort(sla.qr(G, pivoting=True, mode="r")[1][:rT])
    rnd = [np.sort(rng.permutation(n)[:rT]) for _ in range(3)]
    out["table1"][f"{sm}, eps={eps:g}"] = {
        "rank_T": rT, "max_col_norm_colour2": float(np.abs(G[:, c2]).max()), "max_col_norm_colour1": float(np.linalg.norm(G[:, colour1[sm]], axis=0).max()),
        "flow_distinct": int(len(C)), "flow_in_colour1": int(len(np.intersect1d(C, colour1[sm]))),
        "logvol_flow": float(logvol(G, C)), "logvol_qr": float(logvol(G, piv)),
        "E_flow": normEA(A, G[:, C], T), "E_qr": normEA(A, G[:, piv], T),
        "random_rank": [int(np.linalg.matrix_rank(G[:, R], 1e-10 * np.linalg.norm(G, 2))) for R in rnd],
        "random_E": [normEA(A, G[:, R], T) for R in rnd]}
    print(sm, out["table1"][f"{sm}, eps={eps:g}"], flush=True)
for eps, sm in [(1.0, "rbgs"), (1.0, "jacobi"), (0.01, "yline-zebra")]:
    A, M, T, G = problem(eps, sm); nc = 225
    C, Y, hist = flow(G, nc, steps=1500, eta=0.15); C = np.unique(C)
    Ce, ne = exchanges(G, C)
    piv = np.sort(sla.qr(G, pivoting=True, mode="r")[1][:nc]); Cq, nq = exchanges(G, piv)
    rows = {"flow": C, "flow + exchanges": Ce, "QR": piv, "QR + exchanges": Cq, "full coarsening": full}
    rec = {}
    for name, CC in rows.items():
        rec[name] = {"overlap": int(len(np.intersect1d(CC, full))), "logvol": float(logvol(G, CC)),
                     "E": normEA(A, G[:, CC], T), "maxB_maxrho": stab(G, CC)}
    rec["swaps"] = {"flow": ne, "QR": nq}
    out["table2"][f"{sm}, eps={eps:g}"] = rec
    for k, v in rec.items(): print(sm, k, v, flush=True)
json.dump(out, open("results/vol_flow_table.json", "w"), indent=1)
