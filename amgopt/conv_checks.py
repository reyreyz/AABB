"""Numerical checks for the convergence section of tex/geometry.tex.

A1  Rayleigh-Ritz / subspace iteration at fixed theta: observed rate vs (lambda_{r+1}/lambda_r)
A3  deflated Hutchinson: mean and variance vs exact formulas
A4  gradient descent + Armijo on F = 1/2 log||E^k||_F^2 over dense (P, W):
    Noether identity  P_J^T P_J - P_0^T P_0 = sum_j eta_j^2 grad_P^T grad_P  (same for W W^T),
    Armijo summability, gradient decay, cond(WP)
B0  energy-norm bounds  ||E||_A <= ||Pi||_A ||T||_A = ||T||_A / sin theta^A_min
B1  ||E^m|| <= K_k c_k^m  (all methods, all cases), guaranteed cycles to 1e-10
B2  Kreiss lower bound  sup_m ||E^m|| / r^m >= K_r = sup_{|w|>r} (|w|-r) ||(w-E)^{-1}||
"""
import json, sys, time
import numpy as np
import scipy.linalg as sla
sys.argv, _a = sys.argv[:1], sys.argv
exec(open("aniso_twogrid.py").read().split("results = {}")[0])
sys.argv = _a
import jax
import jax.numpy as jnp
from core import Hierarchy, to_dense

out = {}
rng = np.random.default_rng(0)
K = 12

# ------------------------------------------------------------------ A1: Rayleigh-Ritz rate
H = Hierarchy(15, 2, eps=1.0); A, T = dense_parts(H); n, nc = H.n, H.Ppat[0].shape[1]
P0 = np.asarray(to_dense(H.Ppat[0], H.theta0["P"][0]))
X = np.linalg.matrix_power(E_of(A, T, P0, P0.T), K)            # X = E^12, bilinear
lam = np.linalg.eigvalsh(X.T @ X)[::-1]                          # eigenvalues of C = X^T X
gaps = lam[1:21] / lam[:20]
r = int(np.argmin(np.abs(gaps[3:16] - 0.6)) + 4)                 # r in [4,16], moderate gap ~0.6
kappa = lam[r] / lam[r - 1]
Ur = np.linalg.eigh(X.T @ X)[1][:, ::-1][:, :r]
tanang = lambda V: np.tan(sla.subspace_angles(V, Ur).max())
V_si = V_rr = np.linalg.qr(rng.standard_normal((n, r)))[0]
t_si, t_rr, e_rr = [tanang(V_si)], [tanang(V_rr)], []
C = X.T @ X
for j in range(25):
    V_si = np.linalg.qr(C @ V_si)[0]                             # subspace iteration
    Z = np.linalg.qr(np.hstack([V_rr, C @ V_rr]))[0]             # Rayleigh-Ritz on [V, CV]
    w, S = np.linalg.eigh(Z.T @ C @ Z); V_rr = Z @ S[:, ::-1][:, :r]
    t_si.append(tanang(V_si)); t_rr.append(tanang(V_rr))
    e_rr.append(float((lam[r - 1] - w[::-1][r - 1]) / lam[r - 1]))
fit = lambda t: float(np.exp(np.polyfit(np.arange(len(t)), np.log(t), 1)[0]))
cut = lambda t: [x for x in t[1:] if x > 1e-10]                  # above the round-off floor
out["A1"] = {"r": r, "kappa=lam_{r+1}/lam_r": float(kappa), "rate_subspace_iter": fit(cut(t_si)),
             "rate_RR": fit(cut(t_rr)), "tan0": float(t_si[0]), "tan_after_10_SI": float(t_si[10]),
             "bound_after_10_SI": float(kappa ** 10 * t_si[0]), "tan_after_10_RR": float(t_rr[10]),
             "bound_holds_all_j": bool(all(t_si[j] <= 1.0000001 * kappa ** j * t_si[0] + 1e-12
                                           for j in range(len(t_si)))),
             "ritz_err_r_after_5_RR": e_rr[4]}
print("A1", out["A1"], flush=True)

# ------------------------------------------------------------------ A3: Hutchinson
s = 8
V = V_rr; Q = np.eye(n) - V @ V.T
true = np.sum(X ** 2)
Z = rng.standard_normal((6000, n, s))
QZ = Z - np.einsum("ir,krs->kis", V, np.einsum("ir,kis->krs", V, Z))       # Q z
XV = np.sum((X @ V) ** 2)
tail = np.sum(np.einsum("ij,kjl->kil", X, QZ) ** 2, axis=(1, 2)) / s
tau = XV + tail
Z0 = rng.standard_normal((6000, n, s))
tau0 = np.sum(np.einsum("ij,kjl->kil", X, Z0) ** 2, axis=(1, 2)) / s   # no deflation
out["A3"] = {"mean_rel_err": float(abs(tau.mean() - true) / true),
             "var_emp": float(tau.var()), "var_formula": float(2 / s * np.sum((Q @ C @ Q) ** 2)),
             "var_emp_nodefl": float(tau0.var()), "var_formula_nodefl": float(2 / s * np.sum(C ** 2)),
             "rel_sd_bound_sqrt(2/s)": float(np.sqrt(2 / s)), "rel_sd_emp": float(tau.std() / true)}
print("A3", out["A3"], flush=True)

# ------------------------------------------------------------------ A4: GD + Armijo, Noether
H = Hierarchy(15, 2, eps=0.01); A, T = dense_parts(H); n, nc = H.n, H.Ppat[0].shape[1]
Tj = jnp.asarray(T)


def F(P, W):                                                     # 1/2 log ||E^k||_F^2
    E = Tj - P @ jnp.linalg.solve(W @ P, W @ Tj)
    Ek = jnp.linalg.matrix_power(E, K)
    return 0.5 * jnp.log(jnp.sum(Ek ** 2))


vg = jax.jit(jax.value_and_grad(F, argnums=(0, 1)))
Fj = jax.jit(F)
U = np.linalg.svd(T)[0][:, :nc]
P, W = jnp.asarray(U), jnp.asarray(U.T)                          # start at Q^(1)
P_0, W_0 = P, W
SP, SW = jnp.zeros((nc, nc)), jnp.zeros((nc, nc))
c_arm, eta, hist = 0.1, 1.0, []
f, (gP, gW) = vg(P, W)
f0 = float(f); summ = 0.0
for j in range(400):
    g2 = float(jnp.sum(gP ** 2) + jnp.sum(gW ** 2))
    eta = min(2 * eta, 1e3)
    while True:                                                  # Armijo backtracking
        fn = float(Fj(P - eta * gP, W - eta * gW))
        if fn <= float(f) - c_arm * eta * g2:
            break
        eta *= 0.5
    SP = SP + eta ** 2 * gP.T @ gP; SW = SW + eta ** 2 * gW @ gW.T   # Noether bookkeeping
    summ += eta * g2
    hz = float(max(jnp.linalg.norm(P.T @ gP) / (jnp.linalg.norm(P) * jnp.linalg.norm(gP)),
                   jnp.linalg.norm(gW @ W.T) / (jnp.linalg.norm(W) * jnp.linalg.norm(gW))))  # at (P_j, W_j)
    P, W = P - eta * gP, W - eta * gW
    hist.append((j, float(f), np.sqrt(g2), eta, float(np.linalg.cond(W @ P)), hz,
                 (float(f) - fn) / (eta * g2)))                      # effective Armijo constant
    f, (gP, gW) = vg(P, W)
DP = P.T @ P - P_0.T @ P_0; DW = W @ W.T - W_0 @ W_0.T
gn = np.array([h[2] for h in hist])
out["A4"] = {"F0": f0, "F_end": float(f), "c12_start": float(np.exp(f0 / K)), "c12_F_end": float(np.exp(float(f) / K)),
             "noether_P_rel": float(jnp.linalg.norm(DP - SP) / jnp.linalg.norm(SP)),
             "noether_W_rel": float(jnp.linalg.norm(DW - SW) / jnp.linalg.norm(SW)),
             "growth_PtP_rel": float(jnp.linalg.norm(DP) / jnp.linalg.norm(P_0.T @ P_0)),
             "growth_WWt_rel": float(jnp.linalg.norm(DW) / jnp.linalg.norm(W_0 @ W_0.T)),
             "armijo_sum_eta_g2": summ, "armijo_bound_(F0-FJ)/c": float((f0 - float(f)) / c_arm),
             "grad_norm_start": float(gn[0]), "grad_norm_min": float(gn.min()), "grad_norm_end": float(gn[-1]),
             "min_grad2_bound_at_J": float((f0 - float(f)) / (c_arm * sum(h[3] for h in hist))),
             "cond_WP_max": float(max(h[4] for h in hist)), "monotone": bool(all(
                 hist[i + 1][1] <= hist[i][1] for i in range(len(hist) - 1))),
             "horizontality_max_(grad>1e-6)": float(max(h[5] for h in hist if h[2] > 1e-6)),
             "armijo_ratio_min_(grad>1e-6)": float(min(h[6] for h in hist if h[2] > 1e-6)),
             "iters_until_grad>1e-6": int(next(h[0] for h in hist if h[2] > 1e-6))}
out["A4_curve"] = [(h[0], h[1], h[2]) for h in hist[::10]]
print("A4", out["A4"], flush=True)

# ------------------------------------------------------------------ B0: energy-norm bounds
H = Hierarchy(31, 2, eps=0.01); A, T = dense_parts(H); n, nc = H.n, H.Ppat[0].shape[1]
lA, QA = np.linalg.eigh(A); Ah = (QA * np.sqrt(lA)) @ QA.T; Aih = (QA / np.sqrt(lA)) @ QA.T
nA = lambda X: float(np.linalg.norm(Ah @ X @ Aih, 2))           # ||X||_A
U = np.linalg.svd(T)[0][:, :nc]
Ua = np.linalg.svd(Ah @ T @ Aih)[0][:, :nc]; PA = Aih @ Ua
P0 = np.asarray(to_dense(H.Ppat[0], H.theta0["P"][0]))
z = np.load("results/dense_dirichlet_eps0.01_k12_opt.npz")
meths = {"bilinear (Galerkin)": (P0, P0.T @ A), "optimal k=1, energy (Galerkin)": (PA, PA.T @ A),
         "optimal k=1, Euclidean": (U, U.T), "dense k=12": (z["P"], z["W"])}
b0 = {"||T||_A": nA(T), "||T||_2": float(np.linalg.norm(T, 2))}
for name, (P, W) in meths.items():
    Qm = P @ np.linalg.solve(W @ P, W); Pi = np.eye(n) - Qm; E = Pi @ T
    b0[name] = {"||Pi||_A": nA(Pi), "theta_A_min_deg": float(np.degrees(np.arcsin(min(1, 1 / nA(Pi))))),
                "bound ||Pi||_A||T||_A": nA(Pi) * nA(T), "||E||_A": nA(E),
                "||E^12||_A^(1/12)": nA(np.linalg.matrix_power(E, K)) ** (1 / K)}
out["B0"] = b0
print("B0", json.dumps(b0, indent=1), flush=True)

# ------------------------------------------------------------------ B1: K_k c_k^m estimates
S = json.load(open("results/aniso_twogrid_n1000.json")); D = json.load(open("results/aniso_dense_n1000.json"))
tol = 1e-10
b1 = {}
for cs in S:
    curves = {m: np.asarray(S[cs][m][0]) for m in ("bilinear", "opt-2", "ours P,R,M", "ours R=P^T,M")}
    curves["dense k=12"] = np.asarray(D[cs]["dense k=12 init=opt"][0])
    row = {}
    for m, c in curves.items():
        nrm = np.concatenate([[1.0], c ** np.arange(1, len(c) + 1)])   # ||E^j||, j = 0..24
        ck = c[K - 1]
        Kk = float(max(nrm[s_] / ck ** s_ for s_ in range(K)))
        ok = float(max(nrm[m_] / (Kk * ck ** m_) for m_ in range(len(nrm))))   # <= 1 if estimate holds
        mg = int(np.ceil((np.log(tol) - np.log(Kk)) / np.log(ck))) if ck < 1 else None
        hit = np.flatnonzero(nrm <= tol)
        row[m] = {"c12": float(ck), "K12": Kk, "max ||E^m||/(K c^m)": ok, "m_guaranteed": mg,
                  "m_actual": int(hit[0]) if len(hit) else ">24",
                  "cycles_per_digit": float(-1 / np.log10(ck)) if ck < 1 else None}
    b1[cs] = row
out["B1"] = b1
for cs in ("dirichlet_eps0.01", "periodic_eps0.01", "dirichlet_eps1"):
    print("B1", cs, json.dumps(b1[cs]), flush=True)

# ------------------------------------------------------------------ B2: Kreiss constants
b2 = {}
for name in ("optimal k=1, Euclidean", "dense k=12"):
    P, W = meths[name]
    E = (np.eye(n) - P @ np.linalg.solve(W @ P, W)) @ T
    c = np.asarray(S["dirichlet_eps0.01"]["opt-2"][0]) if "optimal" in name else \
        np.asarray(D["dirichlet_eps0.01"]["dense k=12 init=opt"][0])
    rr = float(c[K - 1])                                          # r = c_12 > rho
    best, t0 = 0.0, time.time()
    for dl in np.logspace(-2.5, 1, 9):
        for ph in np.linspace(0, np.pi, 9):
            wv = rr * (1 + dl) * np.exp(1j * ph)
            smin = sla.svdvals(wv * np.eye(n) - E)[-1]
            best = max(best, (abs(wv) - rr) / smin)               # (|w|-r) ||(w-E)^{-1}||
    supm = float(max(c[m_ - 1] ** m_ / rr ** m_ for m_ in range(1, len(c) + 1)))
    b2[name] = {"r": rr, "rho": float(np.abs(np.linalg.eigvals(E)).max()), "Kreiss_K_r (sampled, lower est.)": best,
                "sup_{m<=24} ||E^m||/r^m": supm, "upper e*n*K_r": float(np.e * n * best),
                "time_s": time.time() - t0}
out["B2"] = b2
print("B2", json.dumps(b2, indent=1), flush=True)
# ------------------------------------------------------------------ C: Q^(1) is a critical point (saddle)
from scipy.sparse.linalg import LinearOperator, eigsh
from jax.flatten_util import ravel_pytree
cc = {}
for bc, N, eps in [("dirichlet", 15, 0.01), ("dirichlet", 31, 0.01), ("periodic", 32, 0.01), ("dirichlet", 15, 1.0)]:
    H = Hierarchy(N, 2, eps=eps, bc=bc, shift=1e-6 if bc == "periodic" else 0.0)
    A, T = dense_parts(H); n, nc = H.n, H.Ppat[0].shape[1]
    U = np.linalg.svd(T)[0][:, :nc]; Q1 = U @ U.T; I = np.eye(n)
    red = max(np.linalg.norm((I - Q1) @ T @ Q1), np.linalg.norm(Q1 @ T @ (I - Q1))) / np.linalg.norm(T)
    Tj = jnp.asarray(T)
    def Fk(x):                                                    # x = (P, W) flattened
        P, W = unr(x)
        E = Tj - P @ jnp.linalg.solve(W @ P, W @ Tj)
        return 0.5 * jnp.log(jnp.sum(jnp.linalg.matrix_power(E, K) ** 2))
    x0, unr = ravel_pytree((jnp.asarray(U), jnp.asarray(U.T)))
    g0 = jax.grad(Fk)(x0)
    Pi1 = I - Q1; E1 = Pi1 @ T
    sE = np.linalg.svd(E1, compute_uv=False); sT = np.linalg.svd(T, compute_uv=False)
    rkE, rkT = int((sE > 1e-10 * sE[0]).sum()), int((sT > 1e-10 * sT[0]).sum())
    Ssp = sla.null_space(E1, rcond=1e-10)                             # S = ker E
    PS = Ssp @ Ssp.T; PN = I - PS                                     # orthogonal splitting S + N
    rec = {"reducing_residual": float(red), "|grad F12| at Q1": float(jnp.linalg.norm(g0)),
           "||Pi T Q||/||T|| (T U in U)": float(np.linalg.norm(Pi1 @ T @ Q1) / np.linalg.norm(T)),
           "rank E": rkE, "rank T - nc": rkT - nc, "dim S=ker E": int(Ssp.shape[1]), "2nc": 2 * nc,
           "U in S": float(np.linalg.norm(PN @ U)),
           "S T-inv": float(np.linalg.norm(PN @ T @ PS) / np.linalg.norm(T)),
           "N T-inv": float(np.linalg.norm(PS @ T @ PN) / np.linalg.norm(T)),
           "T S in U": float(np.linalg.norm(Pi1 @ T @ PS) / np.linalg.norm(T))}
    if n <= 256:
        hvp = jax.jit(lambda v: jax.jvp(jax.grad(Fk), (x0,), (v,))[1])
        Hop = LinearOperator((x0.size, x0.size), matvec=lambda v: np.asarray(hvp(jnp.asarray(v))), dtype=float)
        lmin = eigsh(Hop, k=1, which="SA", tol=1e-6, maxiter=3000)[0][0]
        lmax = eigsh(Hop, k=1, which="LA", tol=1e-6, maxiter=3000)[0][0]
        rec.update({"hess_lambda_min": float(lmin), "hess_lambda_max": float(lmax)})
    cc[f"{bc}_N{N}_eps{eps:g}"] = rec
    print("C", bc, N, eps, rec, flush=True)
out["C"] = cc
json.dump(out, open("results/convergence_checks.json", "w"), indent=1)
