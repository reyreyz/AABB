"""P/R flow from random nearest-neighbour P and R (chart = full coarsening, as recovered by the moves), vs the LS start.
Random start: on the 3x3 pattern, F rows of P and of R^T uniform(0,1) normalised to row sum 1; P_C = R_{.C} = 1.
Usage: python local_flow_random.py N"""
import sys, json, time
import numpy as np, scipy.sparse as sp
Ngrid = sys.argv[1]; sys.argv = ["x", Ngrid]
exec(open("local_flow.py").read().split('if __name__ == "__main__":')[0])
C = full                                                            # global used by flow() to fix P_C
P_ls = ls_interp(C)
def random_nn(seed):
    rng = np.random.default_rng(seed); Pc = P_ls.tocoo(); isC = np.zeros(n, bool); isC[C] = True
    v = np.where(isC[Pc.row], 1.0, rng.uniform(0, 1, Pc.nnz))
    M = sp.csr_matrix((v, (Pc.row, Pc.col)), shape=P_ls.shape)
    s = np.asarray(M.sum(1)).ravel(); s[s == 0] = 1
    return sp.diags(1 / s) @ M
out = {"N": N}
for start in ("LS", "random"):
    P0 = P_ls if start == "LS" else random_nn(1); R0 = (P_ls if start == "LS" else random_nn(2)).T.tocsr()
    out[start] = {"start": normEA(P0, R0)}
    for pg, steps in ((False, 600), (True, 600)):
        t0 = time.time()
        Pf, Rf, h = flow(P0, R0 if pg else P0.T.tocsr(), steps=steps, pg=pg)
        out[start]["pg" if pg else "gal"] = {"normEA_rho": normEA(Pf, Rf), "hist": h, "sec": round(time.time() - t0, 1)}
    print(N, start, {k: (v if k == "start" else v["normEA_rho"]) for k, v in out[start].items()}, flush=True)
json.dump(out, open(f"results/local_flow_random_N{N}.json", "w"), indent=1)
