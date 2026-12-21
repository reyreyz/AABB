"""QR + flow: one algorithm for chart C, interpolation P and restriction R.
Cycle: pre T, post T (forward RB-GS both, non-symmetric -> Petrov-Galerkin matters).  E = T (1 - P (R A P)^{-1} R A) T.
F = log |A^{1/2} E A^{-1/2}|_F^2  (exact).
Phase 1  QR      : C = first n_c pivots of pivoted QR of G = T T*      (greedy vertex ascent of Phi = 1/2 log det P^T P).
Phase 2  moves   : C <- C - {c} + {f},  f among the F points where E fails most, c a C point within distance 2;
                   each candidate scored by F with P = NN energy-min interpolation, R = P^T;  best improving move accepted.
         patch   : if no swap improves F: shift the C points within |i - f|_inf <= r of a failing F point f by one cell
                   (8 directions, r in 1, 2, 3, 5, 8, N; no collisions, stay in the grid); best improving shift accepted.
         domain  : also shift whole domains = connected components of C under the lattice links (0, +-2), (+-2, 0);
                   collisions merge, the lost points are refilled one by one at the F point where E (recomputed) fails most.
         compound: if nothing improves, the 5 best domain shifts are each followed by one rebalancing swap
                   (drop a crowded C point, add the F point where the recomputed E fails most).
         swaps also take c among crowded C points (another C point within |.|_inf <= 1), anywhere on the grid.
Phase 3  flow    : P = E_C + W, R^T = E_C + V on the NN pattern of C;  (W, V) <- Adam on F   (gradient flow of F on P and R).
Usage: GRID=N [START=random] python qr_flow.py [perturb]   (perturb: relative perturbation of G before QR, breaks lattice ties)"""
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


log = {"perturb": pert, "N": N}
# ---- phase 1: QR
Gp = G * (1 + pert * np.random.default_rng(0).standard_normal(G.shape)) if pert else G
C = np.sort(sla.qr(Gp, pivoting=True, mode="r")[1][:nc])
start = os.environ.get("START", "qr")
if start == "random":
    C = np.sort(np.random.default_rng(1).choice(n, nc, replace=False))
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
    dC = np.abs(ij[C][:, None] - ij[C][None]).max(2); np.fill_diagonal(dC, 99)
    crowded = C[dC.min(1) <= 1][:12]
    for f in np.argsort(fail)[::-1][:6]:
        for c in crowded:
            if (c, f) not in cand: cand.append((c, f))
    best = (Fc, None)
    shifted = []
    def try_set(C2, tag):
        global best
        P2, o2 = nn_interp(A, ij, C2); F2, E2 = F_gal(P2)
        if tag[0] == "domain": shifted.append((F2, C2, E2, tag))
        if F2 < best[0] - 1e-9: best = (F2, (tag, C2, P2, o2, E2))
    for c, f in cand:
        try_set(np.sort(np.append(C[C != c], f)), ("swap", int(c), int(f)))
    if best[1] is None:                                                # patch shifts
        seen = set()
        for f in np.argsort(fail)[::-1][:4]:
            for r in (1, 2, 3, 5, 8, N):
                inP = np.abs(ij[C] - ij[f]).max(1) <= r
                for d in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    q = ij[C[inP]] + d
                    if (q < 0).any() or (q >= N).any(): continue
                    new = q[:, 0] * N + q[:, 1]
                    C2 = np.sort(np.concatenate([C[~inP], new]))
                    if len(np.unique(C2)) < nc: continue
                    key = C2.tobytes()
                    if key in seen: continue
                    seen.add(key); try_set(C2, ("patch", int(f), r, d))
        # domains: components under axis links of length 2
        par = np.arange(nc); pos = {int(c): k for k, c in enumerate(C)}
        def root(k):
            while par[k] != k: par[k] = par[par[k]]; k = par[k]
            return k
        for k, c in enumerate(C):
            for d in ((0, 2), (2, 0)):
                q = ij[c] + d
                if (q < N).all() and int(q[0] * N + q[1]) in pos: par[root(k)] = root(pos[int(q[0] * N + q[1])])
        lab = np.array([root(k) for k in range(nc)]); comps = [np.flatnonzero(lab == l) for l in np.unique(lab)]
        comps = sorted(comps, key=len)[:-1] if len(comps) > 1 else comps            # never move the largest domain
        for comp in comps:
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                q = np.clip(ij[C[comp]] + d, 0, N - 1)
                keep = np.delete(C, comp)
                C2 = np.unique(np.concatenate([keep, q[:, 0] * N + q[:, 1]]))
                while len(C2) < nc:                                     # refill at the worst F point, recomputed
                    _, Er = F_gal(nn_interp(A, ij, C2)[0]); fr = np.sum((Aih @ Er) ** 2, 1); fr[C2] = -1
                    C2 = np.sort(np.append(C2, int(fr.argmax())))
                key = C2.tobytes()
                if key in seen: continue
                seen.add(key); try_set(C2, ("domain", int(len(comp)), d))
    if best[1] is None:                                                # compound: domain shift + rebalancing swap
        for F2, C2, E2, tag in sorted(shifted, key=lambda x: x[0])[:5]:
            d2 = np.abs(ij[C2][:, None] - ij[C2][None]).max(2); np.fill_diagonal(d2, 99)
            for c in C2[d2.min(1) <= 1][:6]:
                C3 = C2[C2 != c]
                _, Er = F_gal(nn_interp(A, ij, C3)[0]); fr = np.sum((Aih @ Er) ** 2, 1); fr[C3] = -1
                try_set(np.sort(np.append(C3, int(fr.argmax()))), ("compound", tag[1], tag[2], int(c)))
    if best[1] is None:
        break
    tag, C, P, orph, EA = best[1]; Fc = best[0]
    frames.append({"phase": tag[0], "C": C.tolist(), "move": [x if not isinstance(x, tuple) else list(x) for x in tag[1:]], "F": Fc,
                   "E": float(np.linalg.norm(EA, 2)), "orph": orph})
    print(it, tag[0], tag[1:], "F", round(Fc, 4), "overlap", len(np.intersect1d(C, full)),
          "orph", orph, "E", round(frames[-1]["E"], 4), f"{time.time() - t0:.0f}s", flush=True)
log["moves"] = {"n": len(frames) - 1, "n_patch": sum(fr["phase"] == "patch" for fr in frames), "overlap": int(len(np.intersect1d(C, full))), "orphans": orph, **report(P, P.T)}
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
    np.savez(f"results/qr_flow_N{N}_{start}_{mode}_{pert:g}.npz", P=Pf, R=Rf, C=C)
    print(mode, {k: v for k, v in log[f"flow_{mode}"].items() if k != "hist"}, flush=True)
log["full coarsening, NN energy-min"] = report(*(lambda P: (P, P.T))(nn_interp(A, ij, full)[0]))
log["frames"] = frames
json.dump(log, open(f"results/qr_flow_N{N}_{start}_{pert:g}.json", "w"), indent=1)
print("ref full", log["full coarsening, NN energy-min"])
