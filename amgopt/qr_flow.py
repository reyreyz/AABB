"""QR + flow: one algorithm for chart C, interpolation P and restriction R.
Cycle: pre T, post T (forward RB-GS both, non-symmetric -> Petrov-Galerkin matters).  E = T (1 - P (R A P)^{-1} R A) T.
F = log |A^{1/2} E A^{-1/2}|_F^2  (exact).
Phase 1  QR      : C = first n_c pivots of pivoted QR of G = T T*      (greedy vertex ascent of Phi = 1/2 log det P^T P).
Phase 2  moves   : C <- C - {c} + {f},  f among the F points where E fails most, c a C point within distance 2;
                   each candidate scored by F with P = NN energy-min interpolation, R = P^T;  best improving move accepted.
Phase 3  flow    : P = E_C + W, R^T = E_C + V on the NN pattern of C;  (W, V) <- Adam on F   (gradient flow of F on P and R).
Usage: GRID=N python qr_flow.py [perturb]   (perturb: relative perturbation of G before QR, breaks lattice ties)"""
import json, sys, time
import numpy as np
import scipy.linalg as sla
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
pert = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
sys.argv = sys.argv[:1]
import os
exec(open("vol_flow.py").read().replace('if __name__ == "__main__":', 'if False:').replace("N = 31;", "N = int(os.environ.get('GRID', 31));"))
from nn_interp import nn_interp, nn_pattern
full = np.flatnonzero((ij[:, 0] % 2 == 1) & (ij[:, 1] % 2 == 1))
nc = len(full)

A, M, T, G = problem(1.0, "rbgs")
w, U = np.linalg.eigh(A); Ah, Aih = (U * np.sqrt(w)) @ U.T, (U / np.sqrt(w)) @ U.T
TA = Ah @ T @ Aih; X0 = TA @ TA                                     # E_A = TA (1 - Pi_A) TA


def F_gal(P):                                                       # Galerkin: Pi_A = Q Q^T, Q = orth(A^{1/2} P)
    Q = np.linalg.qr(Ah @ P)[0]
    EA = X0 - (TA @ Q) @ (Q.T @ TA)
    return float(np.log(np.sum(EA ** 2))), EA


def report(P, R):
    E = T @ (I - P @ np.linalg.solve(R @ A @ P, R @ A)) @ T
    return {"normEA": float(np.linalg.norm(Ah @ E @ Aih, 2)), "rho": float(np.abs(np.linalg.eigvals(E)).max()),
            "F": float(np.log(np.sum((Ah @ E @ Aih) ** 2)))}


log = {"perturb": pert}
# ---- phase 1: QR
Gp = G * (1 + pert * np.random.default_rng(0).standard_normal(G.shape)) if pert else G
C = np.sort(sla.qr(Gp, pivoting=True, mode="r")[1][:nc])
P, orph = nn_interp(A, ij, C); Fc, EA = F_gal(P)
log["QR"] = {"overlap": int(len(np.intersect1d(C, full))), "orphans": orph, **report(P, P.T)}
print("QR", log["QR"], flush=True)
frames = [{"phase": "QR", "C": C.tolist(), "F": Fc, "E": log["QR"]["normEA"], "orph": orph}]

# ---- phase 2: F-driven moves
t0 = time.time()
for it in range(400):
    isC = np.zeros(n, bool); isC[C] = True
    fail = np.sum((EA @ Ah) ** 2, 1) if False else np.sum((Aih @ EA) ** 2, 1)   # pointwise failure of E at i
    fail[C] = -1
    cand = []
    for f in np.argsort(fail)[::-1][:6]:
        for c in C[np.abs(ij[C] - ij[f]).max(1) <= 2]:
            cand.append((c, f))
    best = (Fc, None)
    for c, f in cand:
        C2 = np.sort(np.append(C[C != c], f)); P2, o2 = nn_interp(A, ij, C2); F2, E2 = F_gal(P2)
        if F2 < best[0] - 1e-9: best = (F2, (c, f, C2, P2, o2, E2))
    if best[1] is None:
        break
    c, f, C, P, orph, EA = best[1]; Fc = best[0]
    frames.append({"phase": "move", "C": C.tolist(), "move": [int(c), int(f)], "F": Fc, "E": float(np.linalg.norm(EA, 2)), "orph": orph})
    print(it, "move", ij[c].tolist(), "->", ij[f].tolist(), "F", round(Fc, 4), "overlap", len(np.intersect1d(C, full)),
          "orph", orph, "E", round(frames[-1]["E"], 4), f"{time.time() - t0:.0f}s", flush=True)
log["moves"] = {"n": len(frames) - 1, "overlap": int(len(np.intersect1d(C, full))), "orphans": orph, **report(P, P.T)}
print("moves", log["moves"], flush=True)

# ---- phase 3: gradient flow of F on the weights of P and R
rows, cols, _ = nn_pattern(ij, C, n)
TAj, Ahj, Aihj, Aj = map(jnp.asarray, (TA, Ah, Aih, A))
P0 = jnp.asarray(np.eye(n)[:, C]); r_, c_ = jnp.asarray(rows), jnp.asarray(cols)
def build(wv):
    return P0.at[r_, c_].set(wv)
def F_pg(W, V):
    P, Rt = build(W), build(V)
    Pi = P @ jnp.linalg.solve(Rt.T @ Aj @ P, Rt.T @ Aj)
    EA = TAj @ (jnp.eye(n) - Ahj @ Pi @ Aihj) @ TAj
    return jnp.log(jnp.sum(EA ** 2))
for mode in ("galerkin", "pg"):
    fg = jax.jit(jax.value_and_grad(lambda W, V: F_pg(W, W) if mode == "galerkin" else F_pg(W, V), argnums=(0, 1)))
    W = V = jnp.asarray(P[rows, cols]); mW = vW = mV = vV = jnp.zeros_like(W); hist = []
    for t in range(600):
        Fv, (gW, gV) = fg(W, V); lr = 3e-3 * 0.1 ** (t / 600)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW ** 2
        W = W - lr * mW / (1 - 0.9 ** (t + 1)) / (jnp.sqrt(vW / (1 - 0.999 ** (t + 1))) + 1e-12)
        if mode == "pg":
            mV = 0.9 * mV + 0.1 * gV; vV = 0.999 * vV + 0.001 * gV ** 2
            V = V - lr * mV / (1 - 0.9 ** (t + 1)) / (jnp.sqrt(vV / (1 - 0.999 ** (t + 1))) + 1e-12)
        else:
            V = W
        if t % 100 == 0 or t == 599:
            hist.append((t, float(Fv))); print(mode, t, float(Fv), flush=True)
    Pf, Rf = np.asarray(build(W)), np.asarray(build(V)).T
    log[f"flow_{mode}"] = {**report(Pf, Rf), "hist": hist}
    np.savez(f"results/qr_flow_N{N}_{mode}_{pert:g}.npz", P=Pf, R=Rf, C=C)
    print(mode, {k: v for k, v in log[f"flow_{mode}"].items() if k != "hist"}, flush=True)
log["full coarsening, NN energy-min"] = report(*(lambda P: (P, P.T))(nn_interp(A, ij, full)[0]))
log["frames"] = frames
json.dump(log, open(f"results/qr_flow_N{N}_{pert:g}.json", "w"), indent=1)
print("ref full", log["full coarsening, NN energy-min"])
