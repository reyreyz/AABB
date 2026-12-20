"""Maximal-volume C/F splitting of the A-optimal coarse space (grassmann.tex, section on the CF chart; test 13).

1. M-bar = M + M^T - M A M^T  (T T* = 1 - M-bar A),  pencil  A v = mu Mt v,  Mt = M-bar^{-1}.
   U* = span{v_1..v_nc} (smallest mu):  ||Pi T||_A^2 = 1 - mu_{nc+1}  (Galerkin, one pre-smoothing).
2. maxvol: C = argmax |det V_C| by swaps;  P = V V_C^{-1} = [X; 1] in the CF chart, |X_ij| <= 1.
3. truncation of X to a local pattern -> sparse CF interpolation; two-grid rates.
"""
import json, sys
import numpy as np
import scipy.linalg as sla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.argv, _a = sys.argv[:1], sys.argv
exec(open("aniso_twogrid.py").read().split("results = {}")[0])
sys.argv = _a
from core import Hierarchy, to_dense


def maxvol(V, C0, tol=1.0 + 1e-8, maxit=20000):
    """Greedy max-volume rows of V (n x k) from initial C0. Returns C, P = V V_C^{-1}, history of log|det V_C|."""
    n, k = V.shape
    C = np.array(C0); isC = np.zeros(n, bool); isC[C] = True
    P = V @ np.linalg.inv(V[C])                                  # P_C = 1:  CF-chart coordinates
    logdet = [np.linalg.slogdet(V[C])[1]]
    for it in range(maxit):
        Pa = np.abs(P); Pa[isC] = 0
        i, j = np.unravel_index(np.argmax(Pa), Pa.shape)         # largest |P_ij|, i in F
        if Pa[i, j] <= tol:                                      # dominant: |X| <= 1
            break
        pij = P[i, j]
        P = P - np.outer(P[:, j], P[i] - np.eye(k)[j]) / pij     # chart change: rank-one (Sherman-Morrison)
        isC[C[j]] = False; isC[i] = True; C[j] = i               # swap: C point j  <->  F point i
        logdet.append(logdet[-1] + np.log(abs(pij)))             # |p_C'| = |P_ij| |p_C|  (Cramer)
        if it % 50 == 49:
            P = V @ np.linalg.inv(V[C])                          # re-orthogonalise against drift
    return C, P, np.array(logdet)


def rates(A, T, P):
    """Galerkin two-grid E = Pi T: ||E||_A, rho(E)."""
    E = E_of(A, T, P, P.T)
    w, Q = np.linalg.eigh(A); Ah, Aih = (Q * np.sqrt(w)) @ Q.T, (Q / np.sqrt(w)) @ Q.T
    return float(np.linalg.norm(Ah @ E @ Aih, 2)), float(np.abs(np.linalg.eigvals(E)).max())


N = 31
out, Cs = {}, {}
rng = np.random.default_rng(1)
for eps in [1.0, 0.1, 0.01, 0.001]:
    H = Hierarchy(N, 2, eps=eps)
    A, T = dense_parts(H); n = H.n
    M = np.asarray(to_dense(H.Ap0, H.theta0["Mpre"][0]))
    Mbar = M + M.T - M @ A @ M.T                                  # T T* = 1 - Mbar A
    mu, Vall = sla.eigh(A, np.linalg.inv(Mbar))                   # A v = mu Mt v, ascending
    nc = H.Ppat[0].shape[1]
    V = np.linalg.qr(Vall[:, :nc])[0]                            # orthonormal frame of U* (same point)
    tA2 = rates(A, T, V)[0] ** 2                                  # check: = 1 - mu_{nc+1}
    Pb = np.asarray(to_dense(H.Ppat[0], H.theta0["P"][0]))
    Cgeo = np.flatnonzero(Pb.max(1) == 1.0)                       # geometric C points (bilinear)
    piv = sla.qr(V.T, pivoting=True, mode="r")[1]
    C, P, ld = maxvol(V, piv[:nc])                                # start: pivoted QR of V^T (optP option 1)
    sing, C2 = 0, None
    for trial in range(20):                                       # random starts (optP option 3)
        c0 = rng.permutation(n)[:nc]
        if np.linalg.svd(V[c0], compute_uv=False).min() < 1e-10:
            sing += 1; continue
        if C2 is None:
            C2, P2, ld2 = maxvol(V, c0)
    k = nc
    X = np.delete(P, C, axis=0); Xn = np.linalg.norm(X, 2)
    # truncation to the pattern of A^d (graph distance <= d from each C point)
    Ab = (np.abs(A) > 0).astype(float); res_tr = {}
    for d in (1, 2, 3):
        Ad = np.linalg.matrix_power(Ab + np.eye(n), d) > 0
        Pt = P * Ad[:, C]
        res_tr[d] = (rates(A, T, Pt) + (int((Pt != 0).sum()),))
    out[f"eps{eps:g}"] = {
        "mu_nc1": float(mu[nc]), "1-mu_nc1": float(1 - mu[nc]), "normEA2_opt": tA2,
        "gap": float(mu[nc] - mu[nc - 1]), "mu_nc": float(mu[nc - 1]),
        "geo_cos_max": float(np.linalg.svd(V[Cgeo], compute_uv=False).min()),
        "mv_cos_max": float(np.linalg.svd(V[C], compute_uv=False).min()),
        "bound_cos": float(1 / np.sqrt(1 + k * (n - k))),
        "mv_logdet": float(ld[-1]), "cramer_check": float(abs(ld[-1] - np.linalg.slogdet(V[C])[1])),
        "logdet_vs_tan": float(abs(ld[-1] + 0.5 * np.linalg.slogdet(np.eye(k) + X.T @ X)[1])), "hadamard": float(0.5 * k * np.log(k)),
        "qrp_start_cos": float(np.linalg.svd(V[piv[:nc]], compute_uv=False).min()),
        "mv_swaps": len(ld) - 1, "mv_maxX": float(np.abs(X).max()), "mv_tan": float(Xn),
        "mv_logdet_gain": float(ld[-1] - ld[0]), "mv_monotone": bool(np.all(np.diff(ld) > 0)),
        "random_singular_of_20": sing,
        "rand_swaps": None if C2 is None else len(ld2) - 1,
        "rand_maxX": None if C2 is None else float(np.abs(np.delete(P2, C2, 0)).max()),
        "rand_logdet": None if C2 is None else float(ld2[-1]),
        "rand_overlap_C": None if C2 is None else int(len(np.intersect1d(C, C2))),
        "bound_tan": float(np.sqrt(k * (n - k))),
        "rates_opt": rates(A, T, V), "rates_bilinear": rates(A, T, Pb),
        "rates_mv_P": rates(A, T, P), "trunc": res_tr,
        "frame_invariance": float(np.abs(maxvol(V @ rng.standard_normal((k, k)), C)[1] - P).max()),
    }
    Cs[eps] = (C, C2)
    print(eps, json.dumps(out[f"eps{eps:g}"]), flush=True)
json.dump(out, open("results/maxvol_cf.json", "w"), indent=1)

# ---- figure: C points chosen by maxvol ---------------------------------------------------------------
axis = "#c2c2c2"
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.45))
for col, eps in enumerate([1.0, 0.1, 0.01, 0.001]):
    ax = axs[col]; r = out[f"eps{eps:g}"]
    g = np.zeros(N * N); g[Cs[eps][0]] = 1
    ax.imshow(g.reshape(N, N).T, cmap="Blues", vmin=0, vmax=1.4, origin="lower", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color(axis)
    ax.set_title(f"ε={eps:g}\n$\\cos\\theta_{{max}}$={r['mv_cos_max']:.3f}, {r['mv_swaps']} swaps", fontsize=7)
fig.text(0.5, 0.01, "C points (225 of 961);  x horizontal (coupling ε),  y vertical (coupling 1)", ha="center", fontsize=7, color="#666666")
fig.tight_layout(rect=(0, 0.06, 1, 0.97))
fig.savefig("tex/fig_maxvol.pdf"); fig.savefig("tex/fig_maxvol.png", dpi=200)
