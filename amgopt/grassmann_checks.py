"""Numerical tests for tex/grassmann.tex (Appendix B).

Test problem: 2D Poisson, 5-point, Dirichlet, N=15 (n=225), red-black Gauss-Seidel pre-smoothing,
two levels (n_c=49) and three levels (225 -> 49 -> 9). F = 1/2 log ||E^k||_F^2, k = 4.
"""
import json, sys
import numpy as np
import scipy.linalg as sla
sys.argv, _a = sys.argv[:1], sys.argv
exec(open("aniso_twogrid.py").read().split("results = {}")[0])
sys.argv = _a
import jax
import jax.numpy as jnp
from core import Hierarchy, to_dense

out, rng, k = {}, np.random.default_rng(0), 4
H = Hierarchy(15, 2, eps=1.0); A, T = dense_parts(H); n, nc = H.n, H.Ppat[0].shape[1]
P0 = np.asarray(to_dense(H.Ppat[0], H.theta0["P"][0])); W0 = P0.T @ A
Aj, Tj = jnp.asarray(A), jnp.asarray(T)
rel = lambda a, b: float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))
sqrtm = lambda X: np.real(sla.sqrtm(X))


def Fpw(P, W):                                                   # 1/2 log ||E^k||_F^2 on M
    E = Tj - P @ jnp.linalg.solve(W @ P, W @ Tj)
    return 0.5 * jnp.log(jnp.sum(jnp.linalg.matrix_power(E, k) ** 2))


def Fgal(P):                                                     # Galerkin locus, W = P^T A
    return Fpw(P, P.T @ Aj)


gPW = jax.jit(jax.grad(Fpw, argnums=(0, 1))); gG = jax.jit(jax.grad(Fgal))
FPWj, FGj = jax.jit(Fpw), jax.jit(Fgal)

# ---- B1: induced metric (4.1), tangent identity (3.4), canonical gradient (5.3) ------------
S = sqrtm(P0.T @ P0); Y = P0 @ np.linalg.inv(S)
X = rng.standard_normal(P0.shape); dP = X - P0 @ np.linalg.solve(P0.T @ P0, P0.T @ X)   # horizontal
Delta = dP @ np.linalg.inv(S)
G = np.linalg.solve(W0 @ P0, W0); Pi = np.eye(n) - P0 @ G
out["B1"] = {"metric (4.1)": rel(np.sum(dP * dP), np.trace(Delta @ S @ S @ Delta.T)),
             "tangent: Pi dP G W on U vs Pi Delta": rel(Pi @ dP @ G @ Y, Pi @ Delta),
             "G W Y = S^-1": rel(G @ Y, np.linalg.inv(S))}
gp, gw = map(np.asarray, gPW(jnp.asarray(P0), jnp.asarray(W0)))
Gcan = gp @ S                                                     # (5.3)
h = 1e-6; Yh = Y + h * (Delta / np.linalg.norm(Delta))           # FD along the Grassmannian
dF_fd = (float(FPWj(jnp.asarray(Yh), jnp.asarray(W0))) - float(FPWj(jnp.asarray(Y - h * Delta / np.linalg.norm(Delta)), jnp.asarray(W0)))) / (2 * h)
out["B1"]["horizontality P^T dF/dP"] = float(np.linalg.norm(P0.T @ gp) / np.linalg.norm(gp))
out["B1"]["canonical gradient vs FD on Gr"] = abs(np.sum(Gcan * Delta) / np.linalg.norm(Delta) - dF_fd) / abs(dF_fd)

# ---- B2: angles (8.1)-(8.2) at a random oblique point ---------------------------------------
Pr = rng.standard_normal((n, nc)); Wr = rng.standard_normal((nc, n))
Qr = Pr @ np.linalg.solve(Wr @ Pr, Wr)
Yr = sla.orth(Pr); Zr = sla.orth(Wr.T).T
out["B2"] = {"||Q|| vs 1/smin(ZY)": rel(np.linalg.norm(Qr, 2), 1 / sla.svdvals(Zr @ Yr).min()),
             "||Q|| vs 1/sin theta_min": rel(np.linalg.norm(Qr, 2),
                                            1 / np.sin(sla.subspace_angles(Yr, sla.null_space(Wr)).min()))}

# ---- B3: holonomy of horizontal transport on Gr(2,4) -----------------------------------------
Qo = np.linalg.qr(rng.standard_normal((4, 4)))[0]
Kk = Qo @ np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 2], [0, 0, -2, 0]], float) @ Qo.T   # exp(2 pi K) = 1
Y0 = np.eye(4)[:, :2]
Ys, m = Y0.copy(), 20000
for i in range(m):                                               # dY/dt = (1 - Y Y^T) K Y, RK4
    f = lambda Yc: (np.eye(4) - Yc @ Yc.T) @ Kk @ Yc
    dt = 2 * np.pi / m
    a1 = f(Ys); a2 = f(Ys + dt / 2 * a1); a3 = f(Ys + dt / 2 * a2); a4 = f(Ys + dt * a3)
    Ys = Ys + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
loop_closed = float(sla.subspace_angles(Ys, Y0).max())           # span(Ys) = span(Y0) ?
O = Y0.T @ Ys
B = Y0.T @ Kk @ Y0; O_pred = sla.expm(-2 * np.pi * B)
S2 = np.diag([1.0, 4.0])
out["B3"] = {"loop closes on Gr (max angle)": loop_closed, "holonomy rotation (deg)": float(np.degrees(np.arctan2(O[1, 0], O[0, 0]))),
             "predicted from exp(-2 pi Y0^T K Y0) (deg)": float(np.degrees(np.arctan2(O_pred[1, 0], O_pred[0, 0]))),
             "weight change ||O^T S^2 O - S^2||/||S^2||": rel(O.T @ S2 @ O, S2)}

# ---- B4: continuous conservation (Gram drift -> 0 linearly in eta) and convergence -----------
def flow(Pinit, Winit, eta, Tend, gal):
    P, W = jnp.asarray(Pinit), jnp.asarray(Winit)
    for _ in range(int(Tend / eta)):
        if gal:
            P = P - eta * gG(P)
        else:
            gp_, gw_ = gPW(P, W); P, W = P - eta * gp_, W - eta * gw_
    return np.asarray(P), np.asarray(W)

b4 = {}
for gal in (True, False):
    drift = []
    for eta in (0.02, 0.01, 0.005):
        P, W = flow(P0, W0, eta, 2.0, gal)
        drift.append(rel(P.T @ P, P0.T @ P0) + (0 if gal else rel(W @ W.T, W0 @ W0.T)))
    b4["galerkin" if gal else "M"] = {"Gram drift at t=2 for eta=.02,.01,.005": drift,
                                       "ratios": [drift[0] / drift[1], drift[1] / drift[2]]}
out["B4"] = b4

# Armijo descent on Phi = ||E^k||_F^2 (Galerkin locus, non-orthonormal start): Phi bounded below
FGj = jax.jit(lambda P: jnp.exp(2 * Fgal(P))); gG = jax.jit(jax.grad(lambda P: jnp.exp(2 * Fgal(P))))
P, eta, c = jnp.asarray(P0), 1.0, 0.1
f, Fs, gn, L, steps = float(FGj(P)), [], [], 0.0, []
for j in range(20000):
    g = gG(P); g2 = float(jnp.sum(g * g)); eta = min(2 * eta, 1e6)
    while float(FGj(P - eta * g)) > f - c * eta * g2:
        eta /= 2
    L += eta * np.sqrt(g2); P = P - eta * g; f = float(FGj(P))
    Fs.append(f); gn.append(np.sqrt(g2)); steps.append(L)
Pn = np.asarray(P)
ck = [0, 999, 4999, 9999, 14999, 19999]
out["B5"] = {"steps": [c_ + 1 for c_ in ck], "Phi": [Fs[c_] for c_ in ck], "Phi start": float(FGj(jnp.asarray(P0))),
             "monotone": bool(all(Fs[i + 1] <= Fs[i] for i in range(len(Fs) - 1))),
             "|grad|": [gn[c_] for c_ in ck], "min |grad| over last 5000": float(min(gn[-5000:])),
             "path length": [steps[c_] for c_ in ck],
             "Gram growth (trace, rel)": float((np.trace(Pn.T @ Pn) - np.trace(P0.T @ P0)) / np.trace(P0.T @ P0)),
             "min eig P^T P / min eig P0^T P0": float(np.linalg.eigvalsh(Pn.T @ Pn).min() / np.linalg.eigvalsh(P0.T @ P0).min())}

# ---- B6: Adam flow vs horizontally projected Adam flow (no momentum) --------------------------
def adam_run(project, eta=2e-3, steps=400, fixedD=False):
    P, W, v = jnp.asarray(P0), jnp.asarray(W0), None
    dF_rel = []
    for j in range(steps):
        gp_, gw_ = gPW(P, W)
        if fixedD and v is not None:
            vP, vW = v
        else:
            vP = gp_ ** 2 if v is None else 0.999 * v[0] + 0.001 * gp_ ** 2
            vW = gw_ ** 2 if v is None else 0.999 * v[1] + 0.001 * gw_ ** 2
        v = (vP, vW)
        dP_ = -gp_ / (jnp.sqrt(vP) + 1e-12); dW_ = -gw_ / (jnp.sqrt(vW) + 1e-12)
        if project:
            dP_ = dP_ - P @ jnp.linalg.solve(P.T @ P, P.T @ dP_)
            dW_ = dW_ - jnp.linalg.solve(W @ W.T, W @ dW_.T).T @ W
        if j == 0:
            dF_rel = float(jnp.sum(gp_ * dP_) + jnp.sum(gw_ * dW_))
        P, W = P + eta * dP_, W + eta * dW_
    return np.asarray(P), np.asarray(W), dF_rel, float(FPWj(P, W))

Pa, Wa, d_a, Fa = adam_run(False); Pb, Wb, d_b, Fb = adam_run(True)
out["B6"] = {"initial dF/dt: unprojected, projected": [d_a, d_b],
             "Gram drift P (unprojected, projected)": [rel(Pa.T @ Pa, P0.T @ P0), rel(Pb.T @ Pb, P0.T @ P0)],
             "Gram drift W (unprojected, projected)": [rel(Wa @ Wa.T, W0 @ W0.T), rel(Wb @ Wb.T, W0 @ W0.T)],
             "cond(WP): start, unprojected, projected": [float(np.linalg.cond(W0 @ P0)), float(np.linalg.cond(Wa @ Pa)),
                                                         float(np.linalg.cond(Wb @ Pb))],
             "F after 400 steps (unprojected, projected)": [Fa, Fb]}
DP = jnp.asarray(rng.uniform(0.5, 2.0, P0.shape)); DW = jnp.asarray(rng.uniform(0.5, 2.0, W0.shape))
def dflow(project, eta, Tend):                                   # theta' = -D o grad, D in [0.5, 2]
    P, W = jnp.asarray(P0), jnp.asarray(W0)
    for _ in range(int(round(Tend / eta))):
        gp_, gw_ = gPW(P, W); dP_, dW_ = -DP * gp_, -DW * gw_
        if project:
            dP_ = dP_ - P @ jnp.linalg.solve(P.T @ P, P.T @ dP_)
            dW_ = dW_ - jnp.linalg.solve(W @ W.T, W @ dW_.T).T @ W
        P, W = P + eta * dP_, W + eta * dW_
    return np.asarray(P), np.asarray(W)
cont = {"unprojected": [], "projected": []}
for eta in (0.01, 0.005, 0.0025):                                # fixed time 0.5: continuous limit
    for proj in (False, True):
        Pc, Wc = dflow(proj, eta, 0.5)
        cont["projected" if proj else "unprojected"].append(rel(Pc.T @ Pc, P0.T @ P0))
out["B6"]["Gram drift P at t=0.5, eta=.01,.005,.0025, D in [0.5,2]"] = cont

# ---- B7: three levels: cascade gauge, balancedness identities and invariants ------------------
H3 = Hierarchy(15, 3, eps=1.0)
A0 = A; T0 = T
P_0 = P0; P_1 = np.asarray(to_dense(H3.Ppat[1], H3.theta0["P"][1]))
A1 = P_0.T @ A0 @ P_0
M_1 = 0.8 * np.diag(1 / np.diag(A1))
R_0, R_1 = P_0.T.copy(), P_1.T.copy()


def E3(P0_, R0_, P1_, R1_, M1_):
    A1_ = R0_ @ A0 @ P0_; A2_ = R1_ @ A1_ @ P1_
    T1_ = jnp.eye(A1_.shape[0]) - M1_ @ A1_
    E1_ = (jnp.eye(A1_.shape[0]) - P1_ @ jnp.linalg.solve(A2_, R1_ @ A1_)) @ T1_
    C1 = (jnp.eye(A1_.shape[0]) - E1_) @ jnp.linalg.inv(A1_)
    return (jnp.eye(A0.shape[0]) - P0_ @ C1 @ R0_ @ A0) @ T0


def F3(*args):
    return 0.5 * jnp.log(jnp.sum(jnp.linalg.matrix_power(E3(*args), k) ** 2))


x3 = [jnp.asarray(z) for z in (P_0, R_0, P_1, R_1, M_1)]
E_ref = np.asarray(E3(*x3))
hh = np.eye(49) + 0.3 * rng.standard_normal((49, 49)); kk = np.eye(49) + 0.3 * rng.standard_normal((49, 49))
hi, ki = np.linalg.inv(hh), np.linalg.inv(kk)
E_casc = np.asarray(E3(*[jnp.asarray(z) for z in (P_0 @ hh, kk @ R_0, hi @ P_1, R_1 @ ki, hi @ M_1 @ ki)]))
E_broken = np.asarray(E3(*[jnp.asarray(z) for z in (P_0 @ hh, kk @ R_0, hi @ P_1, R_1 @ ki, M_1)]))
g3 = [np.asarray(z) for z in jax.grad(F3, argnums=(0, 1, 2, 3, 4))(*x3)]
gP0, gR0, gP1, gR1, gM1 = g3
out["B7"] = {"cascade gauge leaves E unchanged": rel(E_casc, E_ref),
             "fixed smoother breaks it": rel(E_broken, E_ref),
             "identity l=0, P side": rel(P_0.T @ gP0, gP1 @ P_1.T + gM1 @ M_1.T),
             "identity l=0, R side": rel(gR0 @ R_0.T, R_1.T @ gR1 + M_1.T @ gM1),
             "identity l=1 (coarsest): ||P1^T dF/dP1||/||dF/dP1||": float(np.linalg.norm(P_1.T @ gP1) / np.linalg.norm(gP1))}
gr3 = jax.jit(jax.grad(F3, argnums=(0, 1, 2, 3, 4)))
inv = lambda x: (x[0].T @ x[0] - x[2] @ x[2].T - x[4] @ x[4].T, x[2].T @ x[2])
B0, B1_ = inv([np.asarray(z) for z in x3])
drifts = []
for eta in (0.02, 0.01, 0.005):
    x = list(x3)
    for _ in range(int(1.0 / eta)):
        g = gr3(*x); x = [xi - eta * gi for xi, gi in zip(x, g)]
    Bt0, Bt1 = inv([np.asarray(z) for z in x])
    drifts.append((rel(Bt0, B0), rel(Bt1, B1_)))
out["B7"]["balancedness drift at t=1 (B0, B1) for eta=.02,.01,.005"] = drifts
json.dump(out, open("results/grassmann_checks.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
