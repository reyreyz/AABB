"""QR chart (pivoted QR of G = T T*) followed by global LS exchanges (grassmann.tex, test 16).
Exchange: drop the C point whose removal raises e(C) least, add the F point whose addition lowers it most (8 x 8 candidates)."""
import json, sys
import numpy as np
sys.argv, _a = sys.argv[:1], sys.argv
exec(open("chart_search.py").read().split('\nif __name__')[0])
d = json.load(open("results/qr_cf.json"))
def normEA_ideal(C, M):
    F = np.setdiff1d(np.arange(n), C); P = np.zeros((n, len(C))); P[C, np.arange(len(C))] = 1
    P[F] = -np.linalg.solve(A[np.ix_(F, F)], A[np.ix_(F, C)])
    E = (I - P @ np.linalg.solve(P.T @ A @ P, P.T @ A)) @ (I - M @ A); return float(np.linalg.norm(Ah @ E @ Aih, 2))
def polish(st):
    """Global exchange: remove the C point of least error increase, add the F point of largest decrease."""
    for it in range(50):
        C = np.flatnonzero(st.isC); F = np.flatnonzero(~st.isC)
        rm = np.array([st.delta(np.array([c]), np.array([], int))[0] for c in C])
        ad = np.array([st.delta(np.array([], int), np.array([f]))[0] for f in F])
        best = None
        for c in C[np.argsort(rm)[:8]]:
            for f in F[np.argsort(ad)[:8]]:
                dd, data = st.delta(np.array([c]), np.array([f]))
                if dd < -1e-12 and (best is None or dd < best[0]): best = (dd, data)
        if best is None: return it
        st.commit(best[1])
    return it
out = {}
for sm, key in (("rbgs", "kernel 1"), ("jacobi", "kernel 1"), ("jacobi", "kernel 16")):
    M = Ms[sm]; V, r = slow_vectors(M, 56)
    C0 = np.array(d[f"{sm}, full coarsening"][key]["C"]); st = St(V, C0); e0 = st.e(); it = polish(st)
    C = np.flatnonzero(st.isC)
    out[f"{sm}, {key}"] = {"exchanges": it, "e": [e0, st.e()], "overlap": [int(len(np.intersect1d(C0, std))), int(len(np.intersect1d(C, std)))],
                            "normEA": [normEA_ideal(C0, M), normEA_ideal(C, M)], "C": C.tolist()}
    print(sm, key, "exchanges", it, "e", round(e0, 5), "->", round(st.e(), 5), "overlap", len(np.intersect1d(C0, std)), "->", len(np.intersect1d(C, std)),
          "normEA", round(normEA_ideal(C0, M), 3), "->", round(normEA_ideal(C, M), 3), flush=True)
json.dump(out, open("results/qr_cf_polish.json", "w"), indent=1)
