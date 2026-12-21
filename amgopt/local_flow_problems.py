"""Local algorithm (QR -> moves -> P/R flow) on other problems, against the classical Ruge-Stueben split (pyamg).
n_c is set to |C_RS|.  Norm: energy for symmetric A, Euclidean for convection-diffusion.
Usage: PROB=aniso|jump|convdiff|poisson python local_flow_problems.py N [perturb]"""
import sys, json, time
import numpy as np
exec(open("local_flow.py").read().split('if __name__ == "__main__":')[0])
import pyamg
from pyamg.classical.split import RS
Sstr = pyamg.strength.classical_strength_of_connection(A, theta=0.25)
C_rs = np.flatnonzero(RS(Sstr) == 1); nc = len(C_rs)
if os.environ.get("NC") == "full": C_rs = full; nc = len(full)              # reference: full coarsening at n/4
AUTO = os.environ.get("NC") == "auto"                              # n_c = numerical rank found by QR (pivot r^2/max K_ii < 1e-10 stops it)
out = {"prob": PROB, "N": N, "nc": nc, "sym": bool(SYM)}
def chart_stats(C):
    return {"overlap_RS": int(np.isin(C, C_rs).sum()), "overlap_full": int(np.isin(C, full).sum()),
            "colour0": int((ij[C].sum(1) % 2 == 0).sum())}
def quality(C, tag):
    P = ls_interp(C); res = {"LS": normEA(P, P.T.tocsr())}
    globals()["C"] = C                                              # flow() fixes P_C via global C
    Pf, Rf, _ = flow(P, P.T.tocsr(), steps=400, pg=True); res["PG"] = normEA(Pf, Rf)
    print(PROB, tag, res, flush=True); return res
isR = np.zeros(n, bool); isR[C_rs] = True
out["RS"] = {**chart_stats(C_rs), "F_loc": float(sum(r_point(i, isR) for i in range(n)))}
C = local_qr(G, n if AUTO else nc, pert=pert, tol=1e-10 if AUTO else None)
if AUTO: nc = len(C); out["nc"] = nc; out["nc_RS"] = len(C_rs); out["pivots"] = timing["qr_pivots"]
out["QR"] = chart_stats(C); print(PROB, "nc", nc, "QR", out["QR"], flush=True)
C, r, hist, nmov = moves(C)
out["moves"] = {**chart_stats(C), "F_loc": float(r.sum()), "n": nmov, "sec": round(timing["moves"], 1)}
print(PROB, "moves", out["moves"], "F_loc(RS)", out["RS"]["F_loc"], flush=True)
C_ours = C.copy(); out["C"] = C_ours.tolist(); out["C_RS"] = C_rs.tolist()
out["ours"] = quality(C_ours, "ours"); out["RS"]["quality"] = quality(C_rs, "RS")
json.dump(out, open(f"results/local_flow_{PROB}_N{N}" + {"full": "_full", "auto": "_auto"}.get(os.environ.get("NC"), "") + ".json", "w"), indent=1)
