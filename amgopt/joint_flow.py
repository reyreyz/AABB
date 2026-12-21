"""Joint flow: free range P (gradient flow on the convergence measure F) + chart Y (replicator, maxvol of P).

Run 1 (alpha > 0 in the P-flow) showed Theta pulls range P onto span E_C (injection) and destroys F; so Theta acts on Y only.
Run 2 (32 probes) overfit the probes: F fell, ||E||_A stayed 0.975.  Now F is exact:
Q = A^{1/2} P orthonormal, T_A = A^{1/2} T A^{-1/2},  F = log |(1 - Q Q^T) T_A|_F^2 = log(|T_A|^2 - |Q^T T_A|^2)  (Eckart-Young optimum: top nc left sing. vectors).
L(P, Y) = F(P) + beta S(P, Y) / nc,   S = |(1 - N Y) o P (Y^T P)^{-1}|_F^2   (CF-form mass outside the soft 3x3 patches N Y)
P-flow : Riemannian Adam on the Grassmannian, retraction qr                (F, S invariant under P -> P X)
Y-flow : replicator,  fitness d = dTheta/dY - beta dS/dY / nc,  Theta = log|det(Y^T P)|,  dTheta/dY = P (Y^T P)^{-1}
Output : chart C = argmax Y;  CF form  P_hat = P P_C^{-1}  (P_hat_C = I);  sparse P_hat restricted to 3x3 patches; P = G E_C.
"""
import json, sys, time
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.argv = sys.argv[:1]
exec(open("vol_flow.py").read().replace('if __name__ == "__main__":', 'if False:'))
full = np.flatnonzero((ij[:, 0] % 2 == 1) & (ij[:, 1] % 2 == 1))
patch = np.abs(ij[:, None, :] - ij[None, :, :]).max(2) <= 1            # n x n: |i - c|_inf <= 1


def setup(A, T, k=2, nz=32, seed=1):
    w, Q = np.linalg.eigh(A); Ah, Aih = (Q * np.sqrt(w)) @ Q.T, (Q / np.sqrt(w)) @ Q.T
    Z = Aih @ np.random.default_rng(seed).standard_normal((n, nz))
    A_, Ah_, Z_, T_ = map(jnp.asarray, (A, Ah, Z, T))

    def F(P):                                                         # F = log |A^{1/2} E^k Z|^2,  E = (1 - Pi) T
        Ac = P.T @ A_ @ P; X = Z_
        for _ in range(k):
            X = T_ @ X; X = X - P @ jnp.linalg.solve(Ac, P.T @ (A_ @ X))
        return jnp.log(jnp.sum((Ah_ @ X) ** 2))
    return F


def run(A, T, G, nc, beta, steps=2000, lr0=0.02, eta=0.1, seed=0):
    w, U = np.linalg.eigh(A); Ah, Aih = (U * np.sqrt(w)) @ U.T, (U / np.sqrt(w)) @ U.T
    TA, Aihj = jnp.asarray(Ah @ T @ Aih), jnp.asarray(Aih)
    F = lambda Q: jnp.log(jnp.sum(TA ** 2) - jnp.sum((Q.T @ TA) ** 2))     # exact Frobenius measure
    Nj = jnp.asarray(patch, dtype=float)
    def Sf(Q, Y):
        P = Aihj @ Q
        return jnp.sum(((1 - Nj @ Y) * (P @ jnp.linalg.inv(Y.T @ P))) ** 2) / nc
    L = jax.jit(jax.value_and_grad(lambda P, Y: F(P) + beta * Sf(P, Y), argnums=(0, 1)))
    Fj, Sj = jax.jit(F), jax.jit(Sf)
    rng = np.random.default_rng(seed)
    Y = jnp.asarray(rng.dirichlet(np.ones(n), nc).T)
    P = jnp.linalg.qr(jnp.asarray(Ah @ G @ rng.dirichlet(np.ones(n), nc).T))[0]   # here P denotes Q = A^{1/2} P
    m = v = jnp.zeros_like(P); hist = []
    for t in range(steps):
        lr = lr0 * (0.05) ** (t / steps)
        Lv, (gP, gY) = L(P, Y)
        gP = gP - P @ (P.T @ gP)                                       # horizontal (tangent) gradient
        m = 0.9 * m + 0.1 * gP; v = 0.999 * v + 0.001 * gP ** 2        # Adam moments
        P = jnp.linalg.qr(P - lr * (m / (1 - 0.9 ** (t + 1))) / (jnp.sqrt(v / (1 - 0.999 ** (t + 1))) + 1e-12))[0]
        Pp = Aihj @ P
        d = Pp @ jnp.linalg.inv(Y.T @ Pp) - beta * gY                    # chart fitness
        r = d - jnp.sum(Y * d, 0)
        Y = Y * jnp.exp(eta * r / (jnp.abs(r).max(0) + 1e-300)); Y = Y / Y.sum(0)
        if t % 500 == 0 or t == steps - 1:
            hist.append({"t": t, "F": float(Fj(P)), "S": float(Sj(P, Y)), "minmax": float(Y.max(0).min())})
            print("  ", hist[-1], flush=True)
    return Aih @ np.asarray(P), np.asarray(Y), hist


out = {}
for eps, sm in [(1.0, "rbgs"), (0.01, "yline-zebra")]:
    A, M, T, G = problem(eps, sm)
    w, U = np.linalg.eigh(A); sv = np.linalg.svd((U * np.sqrt(w)) @ U.T @ T @ (U / np.sqrt(w)) @ U.T, compute_uv=False)
    res = {"full G E_C": normEA(A, G[:, full], T), "optimal sigma_226(T_A)": float(sv[225])}
    print(res, flush=True)
    for beta in (0.0, 1e-3, 1e-2):
        t0 = time.time()
        P, Y, hist = run(A, T, G, 225, beta)
        C = np.unique(Y.argmax(0))
        rec = {"distinct": int(len(C)), "overlap_full": int(len(np.intersect1d(C, full))),
               "E_free_P": normEA(A, P, T), "hist": hist, "sec": round(time.time() - t0)}
        if len(C) == 225:
            Ph = P @ np.linalg.inv(P[C])                               # CF form, P_hat_C = I
            rec["max|P_hat|"] = float(np.abs(Ph).max())
            rec["E_P_hat_3x3"] = normEA(A, Ph * patch[:, C], T)        # sparse truncation
            rec["E_G_E_C"] = normEA(A, G[:, C], T)                     # smoothed injection on the chart
        res[f"beta={beta:g}"] = rec
        print(eps, sm, beta, {k: v for k, v in rec.items() if k != "hist"}, flush=True)
        out[f"eps={eps:g}, {sm}"] = res
        json.dump(out, open("results/joint_flow.json", "w"), indent=1)
