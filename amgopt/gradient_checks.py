"""Checks for grassmann.tex, sections on the explicit gradients and the smoother (Appendix B, items 8-12).

E = T2 Pi T1, Pi = 1 - P (WP)^{-1} W, W = R A, T_i = 1 - M_i A.  psi = log ||E^k V||_p.
(8)  explicit gradients (6.x) vs reverse-mode AD of the production code (core.make_E), on the sparse patterns
(9)  horizontality  P^T dpsi/dP, dpsi/dR R^T, P^T dpsi/dM1, dpsi/dM2 R^T
(10) dense smoother: the coarse space is pure gauge  (Pi(U,W) Pi(U',W) T = Pi(U',W) T), linear version
(11) sparse smoother: dim S_M  cap  Hom(V,U)
(12) Galerkin + symmetric M: real spectrum;  k = 1 Frobenius smoother subproblem (normal equations)
"""
import json
import numpy as np
import jax
import jax.numpy as jnp
from core import Hierarchy, make_E, to_dense

rng = np.random.default_rng(0)
N, eps, k, p, r = 15, 0.1, 3, 4.0, 4
out = {}


def dense(H, th):
    A, R, P, _ = H.operators(th)
    D = lambda pat, v: np.asarray(to_dense(pat, v))
    return (D(H.Apat[0], A[0]), D(H.Rpat[0], R[0]), D(H.Ppat[0], P[0]),
            D(H.Apat[0], th["Mpre"][0]), D(H.Apat[0], th["Mpost"][0]))


def grads(A, R, P, M1, M2, V):
    """Explicit gradients (forward sweep x_t, adjoint sweep y_t) of psi = log||E^k V||_p."""
    n = len(A); I = np.eye(n); W = R @ A; WP = W @ P
    T1, T2 = I - M1 @ A, I - M2 @ A
    Pi = I - P @ np.linalg.solve(WP, W)
    E = T2 @ Pi @ T1
    xs = [V]
    for t in range(k):
        xs.append(E @ xs[-1])                                    # x_t = E^t V
    X = xs[k]
    s = np.linalg.svd(X, compute_uv=False)
    Om = X @ np.linalg.matrix_power(X.T @ X, int(p / 2 - 1)) / np.sum(s ** p)   # Omega = X (X^T X)^{p/2-1} / ||X||_p^p
    G = dict(P=0, W=0, M1=0, M2=0, PG=0)
    y = Om                                                       # y_k = Omega
    for t in reversed(range(k)):                                 # y_{t+1} = (E^T)^{k-1-t} Omega
        a = T1 @ xs[t]                                           # a_t = T1 x_t
        e = np.linalg.solve(WP, W @ a)                           # e_t = (WP)^{-1} W a_t
        b = a - P @ e                                            # b_t = Pi a_t
        yt = T2.T @ y                                            # y~_t = T2^T y_{t+1}
        z = np.linalg.solve(WP.T, P.T @ yt)                      # z_t = (WP)^{-T} P^T y~_t
        yh = yt - W.T @ z                                        # yhat_t = Pi^T y~_t
        G["P"] = G["P"] - yh @ e.T                               # dpsi/dP  = -sum yhat e^T
        G["W"] = G["W"] - z @ b.T                                # dpsi/dW  = -sum z b^T
        G["M1"] = G["M1"] - yh @ (A @ xs[t]).T                   # dpsi/dM1 = -sum yhat (A x)^T
        G["M2"] = G["M2"] - y @ (A @ b).T                        # dpsi/dM2 = -sum y (A b)^T
        y = T1.T @ yh                                            # y_t = E^T y_{t+1} = T1^T yhat_t
    G["R"] = G["W"] @ A.T                                        # dpsi/dR = dpsi/dW A^T
    G["PG"] = G["P"] + G["R"].T                                  # Galerkin R = P^T
    return G, E, Pi


def perturbed(H, scale=0.2):
    th = {key: [v + scale * np.abs(v).mean() * rng.standard_normal(v.shape) for v in vs]
          for key, vs in H.theta0.items()}
    return {key: [jnp.asarray(v) for v in vs] for key, vs in th.items()}


def logsp(X):
    return jnp.log(jnp.sum(jnp.linalg.svd(X, compute_uv=False) ** p)) / p


V = np.linalg.qr(rng.standard_normal((N * N, r)))[0]
rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))

# ---- (8), (9): free R and Galerkin ------------------------------------------------------------------
for tie in (False, True):
    H = Hierarchy(N, 2, eps=eps, tie_R=tie)
    th = perturbed(H)
    X = make_E(H, "V", (1, 1), k=k, remat=False)[0]
    g_ad = jax.grad(lambda t: logsp(X(t, jnp.asarray(V))))(th)
    A, R, P, M1, M2 = dense(H, th)
    G, E, Pi = grads(A, R, P, M1, M2, V)
    pa, pr, pm = H.Ppat[0], H.Rpat[0], H.Apat[0]
    res = {"P": rel(G["PG" if tie else "P"][pa.rows, pa.cols], np.asarray(g_ad["P"][0])),
           "M1": rel(G["M1"][pm.rows, pm.cols], np.asarray(g_ad["Mpre"][0])),
           "M2": rel(G["M2"][pm.rows, pm.cols], np.asarray(g_ad["Mpost"][0]))}
    if not tie:
        res["R"] = rel(G["R"][pr.rows, pr.cols], np.asarray(g_ad["R"][0]))
        nrm = lambda a, b: float(np.linalg.norm(a) / np.linalg.norm(b))
        res["horiz"] = {"PtGP": nrm(P.T @ G["P"], G["P"]), "GRRt": nrm(G["R"] @ R.T, G["R"]),
                        "PtGM1": nrm(P.T @ G["M1"], G["M1"]), "GM2Rt": nrm(G["M2"] @ R.T, G["M2"])}
    else:
        res["horiz_PtGPgal"] = float(np.linalg.norm(P.T @ G["PG"]) / np.linalg.norm(G["PG"]))
    out["galerkin" if tie else "free"] = res
    print("tie" if tie else "free", res)

# ---- (10) dense smoother: coarse space is gauge -------------------------------------------------------
H = Hierarchy(N, 2, eps=eps); th = perturbed(H)
A, R, P, M1, _ = dense(H, th)
n = len(A); I = np.eye(n); W = R @ A; T = I - M1 @ A
Pi_of = lambda P_: I - P_ @ np.linalg.solve(W @ P_, W)
P2 = P + 0.5 * rng.standard_normal(P.shape)                       # another coarse space U'
Pi, Pi2 = Pi_of(P), Pi_of(P2)
T2 = Pi2 @ T                                                      # equivalent smoother T' = Pi' T
M2 = (I - T2) @ np.linalg.inv(A)                                  # M' = (1 - T') A^{-1}  (dense)
out["gauge_global"] = rel(Pi @ (I - M2 @ A), Pi2 @ T)             # E(U,W,M') = E(U',W,M)
dP = rng.standard_normal(P.shape); h = 1e-6
dE_P = (Pi_of(P + h * dP) @ T - Pi_of(P - h * dP) @ T) / (2 * h)
dM = dP @ np.linalg.solve(W @ P, W @ T @ np.linalg.inv(A))       # dM = dP (WP)^{-1} W T A^{-1}
dE_M = -Pi @ dM @ A
out["gauge_linear"] = rel(dE_M, dE_P)
out["dM_density"] = float(np.mean(np.abs(dM) > 1e-12 * np.abs(dM).max()))
print("gauge", out["gauge_global"], out["gauge_linear"], out["dM_density"])

# ---- (11) sparse smoother: S_M cap Hom(V,U), column by column ------------------------------------------
pm = H.Apat[0]; dim = 0
for j in range(n):
    rows = pm.rows[pm.cols == j]
    Ej = np.eye(n)[:, rows]
    dim += P.shape[1] + len(rows) - np.linalg.matrix_rank(np.hstack([P, Ej]))
out["SM_cap_HomVU"] = int(dim); out["SM_dim"] = int(pm.nnz)
print("sparse fibre dim", dim, "of", pm.nnz)

# ---- (12a) Galerkin + symmetric M: real spectrum --------------------------------------------------------
H = Hierarchy(N, 2, eps=eps, tie_R=True); A, R, P, M1, _ = dense(H, H.theta0)
Pi = I - P @ np.linalg.solve(P.T @ A @ P, P.T @ A)
Ms = 0.5 * (M1 + M1.T) + 0.05 * (lambda B: B + B.T)(rng.standard_normal((n, n)) * (np.abs(A) > 0))
Mn = M1 + 0.1 * rng.standard_normal((n, n)) * (np.abs(A) > 0)
out["imag_sym"] = float(np.abs(np.linalg.eigvals(Pi @ (I - Ms @ A)).imag).max())
out["imag_nonsym"] = float(np.abs(np.linalg.eigvals(Pi @ (I - Mn @ A)).imag).max())
print("imag", out["imag_sym"], out["imag_nonsym"])

# ---- (12b) k = 1 Frobenius smoother subproblem: normal equations on the pattern of A ----------------------
Gm, K = Pi.T @ Pi, A @ A.T
ri, ci = pm.rows, pm.cols
Hn = Gm[np.ix_(ri, ri)] * K[np.ix_(ci, ci)]                      # H_{(ij),(i'j')} = (Pi^T Pi)_{ii'} (A A^T)_{j'j}
rhs = (Gm @ A.T)[ri, ci]                                          # (Pi^T Pi A^T)_S
mopt = np.linalg.solve(Hn, rhs)
Mo = np.zeros((n, n)); Mo[ri, ci] = mopt
Eb, Eo = Pi @ (I - M1 @ A), Pi @ (I - Mo @ A)
gres = ((Gm @ (I - Mo @ A) @ A.T)[ri, ci])
out["k1"] = {"fro_rbgs": float(np.linalg.norm(Eb)), "fro_opt": float(np.linalg.norm(Eo)),
             "two_rbgs": float(np.linalg.norm(Eb, 2)), "two_opt": float(np.linalg.norm(Eo, 2)),
             "rho_rbgs": float(np.abs(np.linalg.eigvals(Eb)).max()),
             "rho_opt": float(np.abs(np.linalg.eigvals(Eo)).max()),
             "grad_res": float(np.linalg.norm(gres) / np.linalg.norm(rhs))}
print("k1", out["k1"])
json.dump(out, open("results/gradient_checks.json", "w"), indent=1)
