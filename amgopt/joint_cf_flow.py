"""Joint flow of range and chart (grassmann.tex, section 'Range and chart together'; test 14).

Coarse space in a CF chart C:  P = [X; 1] (rows F, C), X on the local pattern S(C) = {(i,j): dist(i, c_j) <= d}.
Hybrid functional   Psi(U, C) = F(U) + beta * log det(1 + X^T X)  ( = F - 2 beta log|p_C| ).
  range move : Adam on (X|S(C), M|pattern A) for Psi, chart fixed (no gauge: S_C P = 1).
  chart move : every `every` steps, exchanges (i, c_j) with |X_ij| > tau: rank-one chart change
               P' = P - P[:,j](P[i,:] - e_j)/X_ij, truncation to S(C'), accepted iff Psi decreases.
Two-grid, Galerkin R = P^T, one pre-smoothing T = 1 - M A, F = log ||E^k Z||_F (Gaussian probes Z).
"""
import json, sys, time
import numpy as np
import scipy.linalg as sla
import jax, jax.numpy as jnp
from core import Hierarchy, to_dense

jax.config.update("jax_enable_x64", True)
N, K, NPROBE, D = 31, 12, 32, 2


def setup(eps):
    H = Hierarchy(N, 2, eps=eps)
    A = np.asarray(to_dense(H.Ap0, jnp.asarray(H.Av0)))
    M0 = np.asarray(to_dense(H.Ap0, H.theta0["Mpre"][0]))
    Pb = np.asarray(to_dense(H.Ppat[0], H.theta0["P"][0]))
    Ab = (np.abs(A) > 0).astype(float)
    Dd = np.linalg.matrix_power(Ab, D) > 0                         # graph distance <= D
    return A, M0, Pb, Dd


def masks(Dd, C):
    n = Dd.shape[0]
    mP = Dd[:, C].astype(float); mP[C] = 0                       # S(C): F rows only
    Cm = np.zeros((n, len(C))); Cm[C, np.arange(len(C))] = 1     # P_C = 1
    return mP, Cm


@jax.jit
def psi(X, Mv, mP, Cm, mM, A, Z, beta):
    P = mP * X + Cm                                              # CF frame (11.3)
    M = mM * Mv
    AP = A @ P
    G = P.T @ AP                                                 # Galerkin coarse operator
    def E(Y):
        Y = Y - M @ (A @ Y)                                      # T = 1 - M A
        return Y - P @ jnp.linalg.solve(G, AP.T @ Y)             # Pi (A-orthogonal)
    Y = jax.lax.fori_loop(0, K, lambda t, Y: E(Y), Z)
    F = 0.5 * jnp.log(jnp.sum(Y ** 2))                           # log ||E^k Z||_F
    Xs = mP * X
    vol = jnp.linalg.slogdet(jnp.eye(Xs.shape[1]) + Xs.T @ Xs)[1]   # log det(1+X^T X) = -2 log|p_C|
    return F + beta * vol, (F, vol)

gpsi = jax.jit(jax.value_and_grad(psi, argnums=(0, 1), has_aux=True))


def maxvol(V, C, tol=1.0 + 1e-8):
    """Section 11: exchanges until |X| <= 1;  P = V V_C^{-1}."""
    C = np.array(C); n, k = V.shape
    isC = np.zeros(n, bool); isC[C] = True
    P = V @ np.linalg.inv(V[C])
    while True:
        Pa = np.abs(P); Pa[isC] = 0
        i, j = np.unravel_index(np.argmax(Pa), Pa.shape)
        if Pa[i, j] <= tol:
            return C, P
        P = P - np.outer(P[:, j], P[i] - np.eye(k)[j]) / P[i, j]
        isC[C[j]] = False; isC[i] = True; C[j] = i


def dense_measures(A, P, M):
    n = len(A); I = np.eye(n)
    E = (I - P @ np.linalg.solve(P.T @ A @ P, P.T @ A)) @ (I - M @ A)
    w, Q = np.linalg.eigh(A); Ah, Aih = (Q * np.sqrt(w)) @ Q.T, (Q / np.sqrt(w)) @ Q.T
    return {"c12": float(np.linalg.norm(np.linalg.matrix_power(E, K), 2) ** (1 / K)),
            "rho": float(np.abs(np.linalg.eigvals(E)).max()), "normEA": float(np.linalg.norm(Ah @ E @ Aih, 2))}


def run(eps, C0, X0, beta, swaps, iters=1000, lr=3e-3, every=50, tau=0.25, max_sw=10, ncand=30, seed=0):
    A, M0, Pb, Dd = setup(eps)
    n = len(A); C = np.array(C0); nc = len(C)
    mP, Cm = masks(Dd, C); mM = (np.abs(A) > 0).astype(float)
    X, Mv = X0 * mP, M0.copy()
    st = {"mX": np.zeros_like(X), "vX": np.zeros_like(X), "mM": np.zeros_like(Mv), "vM": np.zeros_like(Mv)}
    rng = np.random.default_rng(seed); Z = rng.standard_normal((n, NPROBE))
    J = lambda: [jnp.asarray(a) for a in (mP, Cm, mM, A, Z)]
    hist, nsw, nrej, t0 = [], 0, 0, time.time()
    b1, b2 = 0.9, 0.999
    for it in range(iters):
        if it % 25 == 0:
            Z = rng.standard_normal((n, NPROBE))
        if swaps and it > 0 and it % every == 0:                    # ---- chart move ----
            tried = set(); acc = 0
            psi_of = lambda X_, mP_, Cm_: float(psi(jnp.asarray(X_), jnp.asarray(Mv), jnp.asarray(mP_),
                                                     jnp.asarray(Cm_), jnp.asarray(mM), jnp.asarray(A),
                                                     jnp.asarray(Z), beta)[0])
            p0 = psi_of(X, mP, Cm)
            while acc < max_sw and len(tried) < ncand:
                Pn = mP * X + Cm
                Xa = np.abs(mP * X)
                order = np.argsort(Xa.ravel())[::-1]
                cand = next(((i, j) for i, j in zip(*np.unravel_index(order[:4 * ncand], Xa.shape))
                             if (i, j) not in tried), None)
                if cand is None or Xa[cand] < tau: break
                i, j = cand; tried.add(cand)
                Pp = Pn - np.outer(Pn[:, j], Pn[i] - np.eye(nc)[j]) / Pn[i, j]   # chart change (11.8)
                C2 = C.copy(); C2[j] = i
                mP2, Cm2 = masks(Dd, C2)
                X2 = Pp * mP2                                    # truncation to S(C')
                p1 = psi_of(X2, mP2, Cm2)
                if p1 < p0:                                      # accept iff Psi decreases
                    C, mP, Cm, X, p0 = C2, mP2, Cm2, X2, p1
                    st["mX"] *= mP; st["vX"] *= mP; nsw += 1; acc += 1
                else:
                    nrej += 1
        (val, (F, vol)), (gX, gM) = gpsi(jnp.asarray(X), jnp.asarray(Mv), *J(), beta)
        gX, gM = np.asarray(gX) * mP, np.asarray(gM) * mM
        lr_t = lr * 0.5 * (1 + np.cos(np.pi * it / iters))
        for key, g in (("X", gX), ("M", gM)):                     # ---- range move: Adam ----
            st["m" + key] = b1 * st["m" + key] + (1 - b1) * g
            st["v" + key] = b2 * st["v" + key] + (1 - b2) * g ** 2
            step = lr_t * (st["m" + key] / (1 - b1 ** (it + 1))) / (np.sqrt(st["v" + key] / (1 - b2 ** (it + 1))) + 1e-12)
            if key == "X": X = X - step
            else: Mv = Mv - step
        if it % 100 == 0 or it == iters - 1:
            hist.append((it, float(F), float(vol), nsw))
    P = mP * X + Cm; M = mM * Mv
    res = dense_measures(A, P, M)
    res.update({"swaps": nsw, "rejected": nrej, "maxX": float(np.abs(mP * X).max()),
                "logdet": float(np.linalg.slogdet(np.eye(nc) + (mP * X).T @ (mP * X))[1]),
                "C": C.tolist(), "hist": hist, "time": time.time() - t0})
    return res


# =====================================================================================================
# Variant 2: dense X + chart-dependent locality.  Range moves change U; chart moves are exact (U fixed)
# and change only the representation terms  lam * L_C(X) + beta * log det(1 + X^T X).
# =====================================================================================================
@jax.jit
def psi2(X, Mv, mF, Cm, mM, A, Z, W, lam, beta):
    Xs = mF * X
    F, vol = psi(X, Mv, mF, Cm, mM, A, Z, 0.0)[1]
    L = jnp.sum(W * Xs ** 2)                                     # locality  sum dist^2 X_ij^2
    return F + lam * L + beta * vol, (F, L, vol)

gpsi2 = jax.jit(jax.value_and_grad(psi2, argnums=(0, 1), has_aux=True))


def chart_terms(X, W, lam, beta):
    return lam * float(np.sum(W * X ** 2)) + beta * float(np.linalg.slogdet(np.eye(X.shape[1]) + X.T @ X)[1])


def run_dense(eps, C0, X0, beta=1e-3, lam=(1e-4, 1e-2), iters=1000, polish=300, lr=3e-3, every=25,
              ncand=200, max_sw=20, d=D, seed=0, swaps=True, power=0, ref_C=None):
    A, M0, Pb, Dd = setup(eps)
    n = len(A); C = np.array(C0); nc = len(C)
    xy = np.stack(np.unravel_index(np.arange(n), (N, N)), 1).astype(float)
    Wof = lambda C: ((xy[:, None, :] - xy[None, C, :]) ** 2).sum(-1)     # dist^2(i, c_j)
    Cm = np.zeros((n, nc)); Cm[C, np.arange(nc)] = 1; mF = 1 - Cm.sum(1, keepdims=True) * np.ones((1, nc))
    W = Wof(C); mM = (np.abs(A) > 0).astype(float)
    X, Mv = X0 * mF, M0.copy()
    chart_hist = []
    if power:                                                    # ---- Riccati phase: chart changes every iteration ----
        I = np.eye(n); G = (I - M0 @ A) @ (I - M0.T @ A)          # T T*  (dominant subspace = U_star)
        for t in range(power):
            P = G @ (X * mF + Cm)                                # range move: P <- T T* P
            Vq = np.linalg.qr(P)[0]
            if np.linalg.svd(Vq[C], compute_uv=False).min() < 1e-8:   # chart lost: restart from pivoted QR
                C = sla.qr(Vq.T, pivoting=True, mode="r")[1][:nc]
            C_old = C.copy()
            C, P = maxvol(Vq, C)                                 # chart move: exchanges until |X| <= 1
            Cm = np.zeros((n, nc)); Cm[C, np.arange(nc)] = 1; mF = 1 - Cm.sum(1, keepdims=True) * np.ones((1, nc))
            X = P * mF
            chart_hist.append((t, int(nc - len(np.intersect1d(C, C_old))),
                               None if ref_C is None else int(len(np.intersect1d(C, ref_C))),
                               float(np.abs(X).max())))
        W = Wof(C)
    st = {k: np.zeros_like(v) for k, v in (("mX", X), ("vX", X), ("mM", Mv), ("vM", Mv))}
    rng = np.random.default_rng(seed); Z = rng.standard_normal((n, NPROBE))
    b1, b2 = 0.9, 0.999; hist = []; nsw = 0; t0 = time.time(); dense_res = None
    total = iters + polish
    for it in range(total):
        dense = it < iters
        lam_t = lam[0] * (lam[1] / lam[0]) ** min(1.0, it / max(1, iters - 1)) if dense else 0.0
        if it % 25 == 0:
            Z = rng.standard_normal((n, NPROBE))
        if it == iters:                                          # ---- truncation to S(C) and polish ----
            mF = Dd[:, C].astype(float) * mF
            X = X * mF; st["mX"][:] = 0; st["vX"][:] = 0
        if dense and swaps and it > 0 and it % every == 0:      # ---- chart move (exact, U unchanged) ----
            for _ in range(max_sw):
                Xs = X * mF
                base = chart_terms(Xs, W, lam_t, beta)
                order = np.argsort(np.abs(Xs).ravel())[::-1][:ncand]
                best = (0.0, None)
                for i, j in zip(*np.unravel_index(order, Xs.shape)):
                    P = Xs + Cm
                    Pp = P - np.outer(P[:, j], P[i] - np.eye(nc)[j]) / P[i, j]   # (11.8), same point U
                    C2 = C.copy(); C2[j] = i
                    Cm2 = np.zeros_like(Cm); Cm2[C2, np.arange(nc)] = 1
                    X2 = Pp * (1 - Cm2.sum(1, keepdims=True))
                    dpsi = chart_terms(X2, Wof(C2), lam_t, beta) - base
                    if dpsi < best[0]:
                        best = (dpsi, (C2, Cm2, X2))
                if best[1] is None:
                    break
                C, Cm, X = best[1]; W = Wof(C); mF = 1 - Cm.sum(1, keepdims=True) * np.ones((1, nc))
                X = X * mF; st["mX"][:] = 0; st["vX"][:] = 0; nsw += 1
        (val, (F, L, vol)), (gX, gM) = gpsi2(jnp.asarray(X), jnp.asarray(Mv), jnp.asarray(mF), jnp.asarray(Cm),
                                             jnp.asarray(mM), jnp.asarray(A), jnp.asarray(Z), jnp.asarray(W),
                                             lam_t, beta if dense else 0.0)
        gX, gM = np.asarray(gX) * mF, np.asarray(gM) * mM
        lr_t = lr * 0.5 * (1 + np.cos(np.pi * (it if dense else it - iters) / (iters if dense else polish)))
        for key, g in (("X", gX), ("M", gM)):
            st["m" + key] = b1 * st["m" + key] + (1 - b1) * g
            st["v" + key] = b2 * st["v" + key] + (1 - b2) * g ** 2
            step = lr_t * (st["m" + key] / (1 - b1 ** (it + 1))) / (np.sqrt(st["v" + key] / (1 - b2 ** (it + 1))) + 1e-12)
            if key == "X": X = X - step
            else: Mv = Mv - step
        if it % 100 == 0 or it == total - 1 or it == iters - 1:
            hist.append((it, float(F), float(L), float(vol), nsw))
        if it == iters - 1:
            dense_res = dense_measures(A, X * mF + Cm, mM * Mv)
    res = dense_measures(A, X * mF + Cm, mM * Mv)
    res.update({"dense_stage": dense_res, "swaps": nsw, "chart_hist": chart_hist, "maxX": float(np.abs(X * mF).max()),
                "nnzX": int((np.abs(X * mF) > 0).sum()), "C": C.tolist(), "hist": hist, "time": time.time() - t0})
    return res


if __name__ == "__main__":
    epss = [float(e) for e in sys.argv[1:]] or [1.0, 0.1, 0.01, 0.001]
    try:
        out = json.load(open("results/joint_cf_flow.json"))
    except FileNotFoundError:
        out = {}
    for eps in epss:
        A, M0, Pb, Dd = setup(eps); n, nc = Pb.shape
        Cstd = np.array([np.flatnonzero(Pb[:, j] == 1.0)[0] for j in range(nc)])
        Mbar = M0 + M0.T - M0 @ A @ M0.T                              # (11.1)
        mu, Vall = sla.eigh(A, np.linalg.inv(Mbar)); V = np.linalg.qr(Vall[:, :nc])[0]   # (11.2)
        Cmv, Pmv = maxvol(V, sla.qr(V.T, pivoting=True, mode="r")[1][:nc])
        o = {"bilinear": dense_measures(A, Pb, M0), "Ustar": dense_measures(A, Pmv, M0), "C_maxvol": Cmv.tolist()}
        cases = {"std chart, fixed": (Cstd, Pb, dict(iters=0, polish=600, swaps=False)),
                 "maxvol chart, fixed": (Cmv, Pmv, dict(iters=0, polish=600, swaps=False)),
                 "joint from std chart": (Cstd, Pb, dict(iters=400, polish=200, lam=(1e-4, 1e-1))),
                 "joint from maxvol chart": (Cmv, Pmv, dict(iters=400, polish=200, lam=(1e-4, 1e-1)))}
        for name, (C0, P0, kw) in cases.items():
            r = run_dense(eps, C0, P0, **kw)
            o[name] = r
            print(f"eps={eps:g} {name:24s} c12={r['c12']:.3f} rho={r['rho']:.3f} |E|_A={r['normEA']:.3f} "
                  f"swaps={r['swaps']} nnz={r['nnzX']} {r['time']:.0f}s", flush=True)
        print(f"eps={eps:g} bilinear {o['bilinear']}  U* {o['Ustar']}", flush=True)
        out[f"eps{eps:g}"] = o
        json.dump(out, open("results/joint_cf_flow.json", "w"), indent=1)
