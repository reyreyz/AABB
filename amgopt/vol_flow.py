"""QR CF splitting as a flow on P (grassmann.tex, test 16).

P = G Y,  G = T T*,  Y = [y_1 .. y_nc],  y_j in the simplex (y >= 0, sum y = 1).
Phi(Y) = 1/2 log det(P^T P) = 1/2 log det(Y^T K Y),  K = G^T G.
For fixed y_k (k != j), Phi is (1/2) log of a convex quadratic in y_j, so its maximum on the simplex is a vertex
y_j = e_c: vertices of the product of simplices are the CF charts, P = G E_C (smoothed injection).
Flow: replicator (Shahshahani-gradient) ascent  dy_ij/dt = y_ij (g_ij - y_j^T g_j),  g = K Y (Y^T K Y)^{-1}.
Discretised as exponentiated gradient.  Greedy vertex ascent from the empty set = column-pivoted QR.
"""
import json, sys, time
import numpy as np
import scipy.linalg as sla
from core import Hierarchy, to_dense
import jax.numpy as jnp

N = 31; n = N * N; I = np.eye(n)
ij = np.stack(np.unravel_index(np.arange(n), (N, N)), 1)


def problem(eps, smoother):
    H = Hierarchy(N, 2, eps=eps)
    A = np.asarray(to_dense(H.Ap0, jnp.asarray(H.Av0)))
    if smoother == "rbgs":
        M = np.asarray(to_dense(H.Ap0, H.theta0["Mpre"][0])); T = I - M @ A
    elif smoother == "jacobi":
        M = 0.8 * np.diag(1 / np.diag(A)); T = I - M @ A
    elif smoother == "yline-zebra":
        T = I.copy()
        for col in (0, 1):
            B = np.zeros((n, n))
            for i in range(col, N, 2):
                L = np.flatnonzero(ij[:, 0] == i); B[np.ix_(L, L)] = np.linalg.inv(A[np.ix_(L, L)])
            T = (I - B @ A) @ T
        M = (I - T) @ np.linalg.inv(A)
    return A, M, T, T @ (I - M.T @ A)


def logvol(G, C):
    return 0.5 * np.linalg.slogdet(G[:, C].T @ G[:, C])[1]


def normEA(A, P, T):
    """||(1 - Pi) T||_A, Pi the A-orthogonal projector on range P (pseudo-inverse: P may be rank deficient)."""
    w, Q = np.linalg.eigh(A); Ah, Aih = (Q * np.sqrt(w)) @ Q.T, (Q / np.sqrt(w)) @ Q.T
    E = (I - P @ np.linalg.pinv(P.T @ A @ P, rcond=1e-12) @ (P.T @ A)) @ T
    return float(np.linalg.norm(Ah @ E @ Aih, 2))


def flow(G, nc, steps=400, eta=0.5, seed=0):
    K = G.T @ G
    rng = np.random.default_rng(seed)
    Y = rng.dirichlet(np.ones(n), nc).T                          # interior start, n x nc
    hist = []
    for t in range(steps):
        S = Y.T @ K @ Y
        g = K @ Y @ np.linalg.inv(S)                              # dPhi/dY
        r = g - np.sum(Y * g, 0)                                  # replicator: g - <y_j, g_j>
        Y = Y * np.exp(eta * r / (np.abs(r).max(0) + 1e-300)); Y /= Y.sum(0)
        if t % 25 == 0 or t == steps - 1:
            hist.append({"t": t, "Phi": 0.5 * np.linalg.slogdet(S)[1], "min_max_y": float(Y.max(0).min())})
    C = Y.argmax(0)
    return C, Y, hist


if __name__ == "__main__":
    cases = [(1.0, "rbgs", 225), (1.0, "rbgs", 465), (1.0, "jacobi", 225), (0.01, "yline-zebra", 465), (0.01, "yline-zebra", 225)]
    full = np.flatnonzero((ij[:, 0] % 2 == 1) & (ij[:, 1] % 2 == 1))
    refs = {"rbgs": np.flatnonzero(ij.sum(1) % 2 == 0), "yline-zebra": np.flatnonzero(ij[:, 0] % 2 == 0)}  # colour sets
    out = {}
    for eps, sm, nc in cases:
        A, M, T, G = problem(eps, sm)
        t0 = time.time(); C, Y, hist = flow(G, nc, steps=1500, eta=0.15); tf = time.time() - t0
        Cu = np.unique(C)
        piv = sla.qr(G, pivoting=True, mode="r")[1][:nc]
        ref = full if nc == 225 else refs[sm]                     # n_c = 465 = rank G: overlap with the colour set
        rec = {"distinct": int(len(Cu)), "min_max_y": hist[-1]["min_max_y"],
               "logvol_flow": logvol(G, Cu) if len(Cu) == nc else None, "logvol_qr": logvol(G, piv), "logvol_classical": logvol(G, ref),
               "overlap_flow": int(len(np.intersect1d(Cu, ref))), "overlap_qr": int(len(np.intersect1d(piv, ref))),
               "overlap_flow_qr": int(len(np.intersect1d(Cu, piv))),
               "normEA_GE_C_flow": normEA(A, G[:, Cu], T), "normEA_GE_C_qr": normEA(A, G[:, piv], T), "sec": round(tf, 1), "hist": hist, "C": Cu.tolist()}
        out[f"eps={eps:g}, {sm}, nc={nc}"] = rec
        print(f"eps={eps:g} {sm} nc={nc}:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items() if k not in ("hist", "C")}, flush=True)
        json.dump(out, open("results/vol_flow.json", "w"), indent=1)


def exchanges(G, C, tol=1e-10, maxit=5000):
    """Vertex coordinate ascent: replace column c_j by g_i when vol grows; ratio^2 = |r_i|^2 (S^-1)_jj + B_ji^2."""
    C = np.array(C); nsw = 0
    gg = np.sum(G * G, 0)
    for it in range(maxit):
        W = G[:, C]; Si = np.linalg.inv(W.T @ W)
        B = Si @ (W.T @ G)                                        # coefficients of every column in the basis W
        r2 = np.maximum(gg - np.sum((W.T @ G) * B, 0), 0)         # |g_i - W B_i|^2
        ratio2 = np.outer(np.diag(Si), r2) + B ** 2
        ratio2[:, C] = 0
        j, i = np.unravel_index(np.argmax(ratio2), ratio2.shape)
        if ratio2[j, i] <= 1 + tol:
            break
        C[j] = i; nsw += 1
    return np.sort(C), nsw
