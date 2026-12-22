"""Multilevel local algorithm on structured levels: does it recover full coarsening on every level?
Level l: N_l x N_l grid, A_l (5-point on the fine grid, 9-point below); multicolour GS
  (fine: red-black; coarse: 4 colours by parity (i mod 2, j mod 2), (odd,odd) first, (even,even) last).
  n_c = |full coarsening| = ((N_l - 1)/2)^2 (target ratio 1/4);  chart: local QR on G = T T*, then moves (local_flow.py);
  P: LS, then Galerkin two-grid flow;  A_{l+1} = P^T A P.  If the chart is full coarsening, level l+1 is the
  ((N_l-1)/2)^2 grid (C points in row-major order = coarse grid order).
References through the same V-cycle and smoother: geometric (full coarsening, bilinear P, Galerkin) and Ruge-Stueben.
Usage: PROB=poisson python ml_full.py N"""
import os, sys, json, time
import numpy as np, scipy.sparse as sp
N0 = int(sys.argv[1]); FLOW = int(os.environ.get("FLOW", "300"))
src_lf = open("local_flow.py").read().split('if __name__ == "__main__":')[0]
sys.argv = ["ml_flow.py", str(N0)]; exec(open("ml_flow.py").read().split("out = {")[0])     # vcycle, measure, A0, pyamg RS


def level_ns(Nl, Al, fine):
    ij_ = np.stack(np.unravel_index(np.arange(Nl * Nl), (Nl, Nl)), 1)
    col = ij_.sum(1) % 2 if fine else (1 - ij_[:, 0] % 2) * 2 + (1 - ij_[:, 1] % 2)
    ns = {"__name__": "level", "A_OVERRIDE": Al, "COLOUR_OVERRIDE": col}
    sys.argv = ["local_flow.py", str(Nl), "1e-6"]; exec(src_lf, ns); return ns, col


def as_level(ns, col, P, R):
    cols = [np.flatnonzero(col == c) for c in range(col.max() + 1)]
    return dict(A=ns["A"], P=P, R=R, T=ns["T"], Tp=ns["Ts"], ncol=len(cols), cols=cols)


def bilinear(Nl):
    Nc = (Nl - 1) // 2; p1 = np.zeros((Nl, Nc))
    for k in range(Nc): p1[2 * k + 1, k] = 1; p1[2 * k, k] += 0.5; p1[2 * k + 2, k] += 0.5
    p1 = sp.csr_matrix(p1); return sp.kron(p1, p1).tocsr()


out = {"prob": PROB, "N": N0, "levels": []}
ours, geo = [], []; Al, Ag, Nl, l = A0, A0, N0, 0
while Nl >= 7:
    t0 = time.time(); ns, col = level_ns(Nl, Al, l == 0); full_l = ns["full"]
    C = ns["local_qr"](ns["G"], len(full_l), pert=1e-6); qr_ov = int(np.isin(C, full_l).sum())
    C, r, hist, nmov = ns["moves"](C); ov = int(np.isin(C, full_l).sum())
    P = ns["ls_interp"](C); info = {"N": Nl, "nc": len(full_l), "QR_overlap": qr_ov, "moves_overlap": ov, "moves": nmov,
                                    "F_loc": float(r.sum()), "tg_LS": ns["normEA"](P, P.T.tocsr())}
    if FLOW:
        ns["C"] = C; P, _, _ = ns["flow"](P, P.T.tocsr(), steps=FLOW, pg=False); info["tg_flow"] = ns["normEA"](P, P.T.tocsr())
    nsg, colg = level_ns(Nl, Ag, l == 0); Pg = bilinear(Nl); info["tg_geo"] = nsg["normEA"](Pg, Pg.T.tocsr())
    info["sec"] = round(time.time() - t0, 1); print(PROB, "level", l, info, flush=True); out["levels"].append(info)
    ours.append(as_level(ns, col, P, P.T.tocsr())); geo.append(as_level(nsg, colg, Pg, Pg.T.tocsr()))
    Al = clean(P.T @ Al @ P); Ag = clean(Pg.T @ Ag @ Pg); Nl = (Nl - 1) // 2; l += 1
    if ov != len(full_l): print("chart is not full coarsening: stop"); break
ours.append(dict(A=Al)); geo.append(dict(A=Ag))
for name, lv in (("ours", ours), ("geometric", geo), ("RS", hierarchy("RS"))):
    out[name] = measure(lv); print(PROB, name, out[name], flush=True)
json.dump(out, open(f"results/ml_full_{PROB}_N{N0}.json", "w"), indent=1, default=str)
