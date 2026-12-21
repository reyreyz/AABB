"""QR CF splitting for anisotropic diffusion  -eps u_xx - u_yy  (x = first index, strong coupling along y = second index).

C = first n_c pivots of column-pivoted QR of G = T T*, then global LS exchanges (as in qr_cf_polish.py).
Reference charts: semi-coarsening along the strong direction (y odd, 465 points), along the weak direction (x odd),
full coarsening (225), checkerboard (481).  Judge: ||E||_A with the ideal interpolation P = [-A_FF^{-1} A_FC; 1].
Usage: python aniso_qr.py eps
"""
import json, sys
import numpy as np
import scipy.linalg as sla
eps = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01
sys.argv = sys.argv[:1]
exec(open("chart_search.py").read().split('\nif __name__')[0])     # St, fit, slow_vectors (globals A, Ms replaced below)

H = Hierarchy(N, 2, eps=eps)
A = np.asarray(to_dense(H.Ap0, jnp.asarray(H.Av0)))
w_, Q_ = np.linalg.eigh(A); Ah, Aih = (Q_ * np.sqrt(w_)) @ Q_.T, (Q_ / np.sqrt(w_)) @ Q_.T
Ms = {"rbgs": np.asarray(to_dense(H.Ap0, H.theta0["Mpre"][0])), "jacobi": 0.8 * np.diag(1 / np.diag(A))}
refs = {"semi y (strong)": np.flatnonzero(ij[:, 1] % 2 == 1), "semi x (weak)": np.flatnonzero(ij[:, 0] % 2 == 1),
        "full": std, "checkerboard": red}


def normEA_ideal(C, M):
    F = np.setdiff1d(np.arange(n), C)
    P = np.zeros((n, len(C))); P[C, np.arange(len(C))] = 1
    P[F] = -np.linalg.solve(A[np.ix_(F, F)], A[np.ix_(F, C)])
    E = (I - P @ np.linalg.solve(P.T @ A @ P, P.T @ A)) @ (I - M @ A)
    return float(np.linalg.norm(Ah @ E @ Aih, 2))


def polish(st, maxit=60):
    exch = []
    for it in range(maxit):
        C = np.flatnonzero(st.isC); F = np.flatnonzero(~st.isC)
        rm = np.array([st.delta(np.array([c]), np.array([], int))[0] for c in C])
        ad = np.array([st.delta(np.array([], int), np.array([f]))[0] for f in F])
        best = None
        for c in C[np.argsort(rm)[:8]]:
            for f in F[np.argsort(ad)[:8]]:
                d, data = st.delta(np.array([c]), np.array([f]))
                if d < -1e-12 and (best is None or d < best[0]): best = (d, data, c, f)
        if best is None: break
        st.commit(best[1]); exch.append((int(best[2]), int(best[3])))
    return exch


def ov(C):
    return {k: int(len(np.intersect1d(C, R))) for k, R in refs.items() if len(R) == len(C)}


out = {"eps": eps}
for sm, M in Ms.items():
    G = (I - M @ A) @ (I - M.T @ A)
    R, piv = sla.qr(G, pivoting=True, mode="r")
    res = {"Rkk": np.abs(np.diag(R))[:600].tolist(), "piv": piv[:600].tolist(),
           "refs": {k: normEA_ideal(Rf, M) for k, Rf in refs.items()}}
    for nc in (465, 225, 481):
        C0 = np.sort(piv[:nc])
        V, r = slow_vectors(M, nc // 4)
        st = St(V, C0); e0 = st.e(); ex = polish(st); C = np.flatnonzero(st.isC)
        res[f"nc={nc}"] = {"qr": {"overlap": ov(C0), "normEA": normEA_ideal(C0, M), "e": e0, "C": C0.tolist()},
                           "polished": {"overlap": ov(C), "normEA": normEA_ideal(C, M), "e": st.e(), "C": C.tolist(),
                                        "exchanges": ex},
                           "e_refs": {k: St(V, Rf).e() for k, Rf in refs.items() if len(Rf) == nc}}
        q, p = res[f"nc={nc}"]["qr"], res[f"nc={nc}"]["polished"]
        print(f"eps={eps} {sm} nc={nc}: QR {q['overlap']} {q['normEA']:.3f} | polished ({len(ex)} ex) {p['overlap']} "
              f"{p['normEA']:.3f} | e qr {e0:.4f} pol {st.e():.4f} refs {res[f'nc={nc}']['e_refs']}", flush=True)
    print(f"eps={eps} {sm} reference normEA", {k: round(v, 3) for k, v in res["refs"].items()}, flush=True)
    out[sm] = res
    json.dump(out, open(f"results/aniso_qr_{eps:g}.json", "w"), indent=1)
