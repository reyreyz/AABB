"""QR-based CF splittings for Poisson (grassmann.tex, test 16).

C = first n_c pivots of a column-pivoted QR of a matrix K whose columns are indexed by grid points:
  sharp   : K = V^T,  V = n_c slowest vectors of the pencil A v = mu Mbar^{-1} v (= U*)
  rand k  : K = (G^k Z)^T, Z Gaussian n x n_c, G = T T*          (no eigenvectors)
  kernel k: K = G^k                                              (no eigenvectors, no randomness)
Judged by overlap with the classical chart, best overlap with any shifted lattice of the same type,
and ||E||_A with the ideal interpolation P = [-A_FF^{-1} A_FC; 1] of that chart.
"""
import json, sys
import numpy as np
import scipy.linalg as sla
sys.argv, _a = sys.argv[:1], sys.argv
exec(open("chart_criteria.py").read().split("out = {}")[0])
sys.argv = _a

w_, Q_ = np.linalg.eigh(A); Ah, Aih = (Q_ * np.sqrt(w_)) @ Q_.T, (Q_ / np.sqrt(w_)) @ Q_.T
par = [np.flatnonzero((ij[:, 0] % 2 == a) & (ij[:, 1] % 2 == b)) for a in (0, 1) for b in (0, 1)]
cb = [red, np.flatnonzero(ij.sum(1) % 2 == 1)]


def normEA_ideal(C, M):
    F = np.setdiff1d(np.arange(n), C)
    P = np.zeros((n, len(C))); P[C, np.arange(len(C))] = 1
    P[F] = -np.linalg.solve(A[np.ix_(F, F)], A[np.ix_(F, C)])
    E = (I - P @ np.linalg.solve(P.T @ A @ P, P.T @ A)) @ (I - M @ A)
    return float(np.linalg.norm(Ah @ E @ Aih, 2))


def qr_chart(K, nc):
    return np.sort(sla.qr(K, pivoting=True, mode="r")[1][:nc])


out = {}
rng = np.random.default_rng(0)
for sm, M in Ms.items():
    G = (I - M @ A) @ (I - M.T @ A)
    Mbar = M + M.T - M @ A @ M.T
    mu, Vall = sla.eigh(A, np.linalg.inv(Mbar))
    for target, ref, lat in (("full coarsening", std, par), ("checkerboard", red, cb)):
        nc = len(ref); res = {}
        Ks = {"sharp": Vall[:, :nc].T}
        Gk = I.copy(); kk = 0
        for k in (1, 2, 4, 8, 16, 32, 64):
            while kk < k:
                Gk = G @ Gk; kk += 1
            Ks[f"kernel {k}"] = Gk
            Ks[f"rand {k}"] = (Gk @ rng.standard_normal((n, nc))).T
        for name, K in Ks.items():
            C = qr_chart(K, nc)
            res[name] = {"overlap": int(len(np.intersect1d(C, ref))),
                         "best_lattice": int(max(len(np.intersect1d(C, L)) for L in lat)),
                         "normEA": normEA_ideal(C, M), "C": C.tolist()}
        res["classical"] = {"overlap": nc, "best_lattice": nc, "normEA": normEA_ideal(ref, M), "C": ref.tolist()}
        out[f"{sm}, {target}"] = res
        for name, r in res.items():
            print(sm, target, name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "C"}, flush=True)
json.dump(out, open("results/qr_cf.json", "w"), indent=1)
