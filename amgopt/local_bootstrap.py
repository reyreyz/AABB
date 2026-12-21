"""Bootstrap test vectors for the chart criterion (anisotropic case).
Round: P = LS interpolation on chart C;  E = T (1 - P A_c^{-1} P^T A) T;  V_boot = E^k z (slow errors of the current cycle);
V = [T^6 Z (24 vectors), V_boot (mb vectors)];  chart <- moves descending F_loc on V.   Reference: Ruge-Stueben (pyamg).
Usage: PROB=aniso python local_bootstrap.py N [rounds]"""
import sys, json, os
import numpy as np
rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 4
sys.argv = ["x", sys.argv[1], "1e-6"]
exec(open("local_flow.py").read().split('if __name__ == "__main__":')[0])
import pyamg; from pyamg.classical.split import RS
C_rs = np.flatnonzero(RS(pyamg.strength.classical_strength_of_connection(A, theta=0.25)) == 1); nc = len(C_rs)
semi = np.flatnonzero(ij[:, 0] % 2 == 1)                         # every other line across the strong direction
V0 = V.copy(); rngb = np.random.default_rng(11); mb, kb = 24, 3


def set_V(Vnew):
    global V, Vn2, Vi
    V = Vnew; Vn2 = np.sum(V ** 2, 1) + 1e-300; Vi = np.hstack([V, np.full((n, 1), 10.0 / np.sqrt(n))])


def boot(C):                                                      # slow errors of the current two-grid cycle
    P = ls_interp(C); lu = spla.splu((P.T @ A @ P).tocsc())
    X = probes(mb, rngb) if SYM else rngb.standard_normal((n, mb))
    for _ in range(kb):
        X = T @ (T @ X - P @ lu.solve(P.T @ (A @ (T @ X)))); X /= np.linalg.norm(X, axis=0)
    return X


def Floc_of(C):
    isC = np.zeros(n, bool); isC[C] = True; return float(sum(r_point(i, isC) for i in range(n)))


def stats(C):
    P = ls_interp(C)
    return {"overlap_RS": int(np.isin(C, C_rs).sum()), "on_semi_lines": int(np.isin(C, semi).sum()), "nc": len(C),
            "LS_normEA": round(normEA(P, P.T.tocsr())[0], 4)}


out = {"prob": PROB, "N": N, "nc": nc}
C = moves(local_qr(G, nc, pert=1e-6))[0]
out["round 0 (smoothed vectors only)"] = {**stats(C), "F_loc": Floc_of(C)}
print("round 0", out["round 0 (smoothed vectors only)"], flush=True)
# 1. discrimination with bootstrap vectors from the current (round-0) cycle
set_V(np.hstack([V0, boot(C)]))
out["discrimination"] = {name: Floc_of(c) for name, c in (("ours", C), ("RS", C_rs), ("semi lines", semi))}
print("F_loc on [smoothed, boot(ours)]:", out["discrimination"], flush=True)
# 2. bootstrap loop
for rd in range(1, rounds + 1):
    set_V(np.hstack([V0, boot(C)]))
    C = moves(C)[0]
    out[f"round {rd}"] = {**stats(C), "F_loc": Floc_of(C), "F_loc_RS": Floc_of(C_rs)}
    print("round", rd, out[f"round {rd}"], flush=True)
C_ours = C.copy(); out["C"] = C_ours.tolist(); globals()["C"] = C
Pf, Rf, _ = flow(ls_interp(C), ls_interp(C).T.tocsr(), steps=400, pg=True)
out["final PG flow"] = normEA(Pf, Rf); globals()["C"] = C_rs
Pr, Rr, _ = flow(ls_interp(C_rs), ls_interp(C_rs).T.tocsr(), steps=400, pg=True)
out["RS PG flow"] = normEA(Pr, Rr); out["RS"] = stats(C_rs)
print("final PG", out["final PG flow"], "RS PG", out["RS PG flow"], "RS", out["RS"], flush=True)
json.dump(out, open(f"results/local_bootstrap_{PROB}_N{N}.json", "w"), indent=1)
