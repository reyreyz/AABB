"""Do we need QR?  Chart moves of local_flow.py started from a random chart of n_c points (no QR).
Usage: python local_moves_random.py N seed"""
import sys, json, time
import numpy as np
Ngrid, seed = sys.argv[1], int(sys.argv[2]); sys.argv = ["x", Ngrid]
exec(open("local_flow.py").read().split('if __name__ == "__main__":')[0])
C0 = np.sort(np.random.default_rng(seed).choice(n, nc, replace=False))
isCf = np.zeros(n, bool); isCf[full] = True; Ffull = float(sum(r_point(i, isCf) for i in range(n)))
t0 = time.time()
C, r, hist, nmov = moves(C0)
P = ls_interp(C)
out = {"N": N, "seed": seed, "start_overlap": int(np.isin(C0, full).sum()), "overlap": int(np.isin(C, full).sum()), "nc": nc,
       "F_loc": float(r.sum()), "F_loc_full": Ffull, "moves": nmov, "sec": round(time.time() - t0, 1),
       "LS_normEA_rho": normEA(P, P.T.tocsr())}
print(out, flush=True)
json.dump(out, open(f"results/local_moves_random_N{N}_s{seed}.json", "w"), indent=1)
