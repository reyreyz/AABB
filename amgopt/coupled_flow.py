"""Coupled volume flow  Psi = Phi_P (+ Phi_R) - lam F  (tex/volflow.tex, Sec. 6) and Petrov-Galerkin.

E = T_post (1 - Pi) T_pre,  Pi = P (R A P)^{-1} R A.
Galerkin   : P = G Y,  R = P^T,                 G  = T_pre T_pre^*.
Petrov-Gal.: P = G Y,  R^T = G' Y_R,             G' = T_post^* T_post   (E^* has coarse space R^T, pre-smoother T_post^*).
F = log |A^{1/2} E^k Z|_F^2 with A-normalised Gaussian probes Z (k = 2, 32 probes); gradient by JAX.
Flow on each block: replicator  dy_ij = y_ij (d_ij - sum_k y_kj d_kj),  d = K Y S^{-1} - lam dF/dY,  exponentiated-gradient steps.
Usage: python coupled_flow.py <experiment>   (experiment: lam | pg)
"""
import json, sys, time
import numpy as np
import scipy.linalg as sla
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
exp_name = sys.argv[1] if len(sys.argv) > 1 else "lam"
sys.argv = sys.argv[:1]
exec(open("vol_flow.py").read().replace('if __name__ == "__main__":', 'if False:'))
full = np.flatnonzero((ij[:, 0] % 2 == 1) & (ij[:, 1] % 2 == 1))


def setup(A, Tpre, Tpost, k=2, nz=32, seed=1):
    w, Q = np.linalg.eigh(A); Ah, Aih = (Q * np.sqrt(w)) @ Q.T, (Q / np.sqrt(w)) @ Q.T
    Z = Aih @ np.random.default_rng(seed).standard_normal((n, nz))
    A_, Ah_, Z_, T1, T2 = map(jnp.asarray, (A, Ah, Z, Tpre, Tpost))

    def F(P, R):
        RA = R @ A_; Ac = RA @ P; X = Z_
        for _ in range(k):
            X = T1 @ X; X = X - P @ jnp.linalg.solve(Ac, RA @ X); X = T2 @ X
        return jnp.log(jnp.sum((Ah_ @ X) ** 2))
    return F, Ah, Aih


def metrics(A, Ah, Aih, Tpre, Tpost, P, R):
    E = Tpost @ (I - P @ np.linalg.solve(R @ A @ P, R @ A)) @ Tpre
    return {"normEA": float(np.linalg.norm(Ah @ E @ Aih, 2)), "rho": float(np.abs(np.linalg.eigvals(E)).max())}


def run(G, G2, F, nc, lam, steps=1000, eta=0.15, seed=0, pg=False, Y0=None):
    """Joint replicator flow on Y (and Y_R if pg)."""
    Gj, G2j = jnp.asarray(G), jnp.asarray(G2)
    K, K2 = Gj.T @ Gj, G2j.T @ G2j
    if pg:
        Fy = lambda Y, YR: F(Gj @ Y, (G2j @ YR).T)
    else:
        Fy = lambda Y, YR: F(Gj @ Y, (Gj @ Y).T)
    gF = jax.jit(jax.value_and_grad(Fy, argnums=(0, 1)))

    @jax.jit
    def block(Y, Kb, h):
        S = Y.T @ Kb @ Y
        d = Kb @ Y @ jnp.linalg.inv(S) - lam * h
        r = d - jnp.sum(Y * d, 0)
        Y = Y * jnp.exp(eta * r / (jnp.abs(r).max(0) + 1e-300))
        return Y / Y.sum(0), 0.5 * jnp.linalg.slogdet(S)[1]

    rng = np.random.default_rng(seed)
    Y = jnp.asarray(rng.dirichlet(np.ones(n), nc).T if Y0 is None else Y0)
    YR = jnp.asarray(rng.dirichlet(np.ones(n), nc).T) if pg else Y
    hist = []
    for t in range(steps):
        Fv, (hY, hR) = gF(Y, YR)
        Y, phi = block(Y, K, hY)
        if pg:
            YR, phiR = block(YR, K2, hR)
        if t % 100 == 0 or t == steps - 1:
            hist.append({"t": t, "F": float(Fv), "Phi": float(phi), "minmax": float(jnp.min(jnp.max(Y, 0)))})
    return np.asarray(Y), np.asarray(YR), hist


def chart(Y):
    C = np.unique(Y.argmax(0))
    return C


out = {}
if exp_name == "lam":
    # Galerkin, pre-smoothing only (as in the note): does the convergence term move the chart?
    for eps, sm in [(1.0, "rbgs"), (1.0, "jacobi"), (0.01, "yline-zebra")]:
        A, M, T, G = problem(eps, sm)
        F, Ah, Aih = setup(A, T, I)
        piv = np.sort(sla.qr(G, pivoting=True, mode="r")[1][:225])
        res = {"QR": {**metrics(A, Ah, Aih, T, I, G[:, piv], G[:, piv].T), "overlap": int(len(np.intersect1d(piv, full)))},
               "full": metrics(A, Ah, Aih, T, I, G[:, full], G[:, full].T)}
        print(eps, sm, "QR", res["QR"], "full", res["full"], flush=True)
        for start in ("random", "QR"):
            for lam in (0.0, 1.0, 3.0, 10.0, 30.0, 100.0):
                t0 = time.time()
                Y0 = None if start == "random" else np.asarray(0.95 * np.eye(n)[:, piv] + 0.05 / n)
                Y, _, hist = run(G, G, F, 225, lam, Y0=Y0)
                C = chart(Y)
                rec = {"distinct": int(len(C)), "overlap": int(len(np.intersect1d(C, full))),
                       "overlap_QR": int(len(np.intersect1d(C, piv))), "minmax": hist[-1]["minmax"], "F_end": hist[-1]["F"],
                       "soft": metrics(A, Ah, Aih, T, I, G @ Y, (G @ Y).T), "sec": round(time.time() - t0, 1), "hist": hist}
                if len(C) == 225:
                    rec["vertex"] = metrics(A, Ah, Aih, T, I, G[:, C], G[:, C].T)
                res[f"{start}, lam={lam:g}"] = rec
                print(eps, sm, start, lam, {k: v for k, v in rec.items() if k != "hist"}, flush=True)
                out[f"eps={eps:g}, {sm}"] = res
                json.dump(out, open("results/coupled_flow_lam.json", "w"), indent=1)

if exp_name == "pg":
    # non-symmetric cycle: pre = post = forward sweep T.  Galerkin vs Petrov-Galerkin (R^T = G' E_{C_R}).
    for eps, sm in [(1.0, "rbgs"), (0.01, "yline-zebra")]:
        A, M, T, G = problem(eps, sm)
        Ts = I - M.T @ A                                             # T^*
        G2 = Ts @ T                                                  # G' = T_post^* T_post, T_post = T
        w, Q = np.linalg.eigh(A); Ah, Aih = (Q * np.sqrt(w)) @ Q.T, (Q / np.sqrt(w)) @ Q.T
        col1 = np.flatnonzero(ij.sum(1) % 2 == 0) if sm == "rbgs" else np.flatnonzero(ij[:, 0] % 2 == 0)
        nz2 = np.linalg.norm(G2, axis=0)
        res = {"G' columns: max norm on colour 1 / colour 2": [float(nz2[col1].max()), float(np.delete(nz2, col1).max())]}
        F, _, _ = setup(A, T, T)
        for nc in (225, 465):
            Cp = np.sort(sla.qr(G, pivoting=True, mode="r")[1][:nc])
            Cr = np.sort(sla.qr(G2, pivoting=True, mode="r")[1][:nc])
            P, Rt = G[:, Cp], G2[:, Cr]
            r = {"C_P in colour 1": int(len(np.intersect1d(Cp, col1))), "C_R in colour 1": int(len(np.intersect1d(Cr, col1))),
                 "Galerkin (pre T, post T)": metrics(A, Ah, Aih, T, T, P, P.T),
                 "Petrov-Galerkin (R^T = G' E_CR)": metrics(A, Ah, Aih, T, T, P, Rt.T),
                 "Galerkin, symmetric cycle (pre T, post T*)": metrics(A, Ah, Aih, T, Ts, P, P.T)}
            if nc == 225:
                for lam in (0.0, 10.0):
                    Y, YR, hist = run(G, G2, F, nc, lam, pg=True)
                    C, CR = chart(Y), chart(YR)
                    rr = {"distinct": [int(len(C)), int(len(CR))], "C_R in colour 1": int(len(np.intersect1d(CR, col1))),
                          "soft": metrics(A, Ah, Aih, T, T, G @ Y, (G2 @ YR).T)}
                    if len(C) == nc and len(CR) == nc:
                        rr["vertex"] = metrics(A, Ah, Aih, T, T, G[:, C], G2[:, CR].T)
                    r[f"PG coupled flow lam={lam:g}"] = rr
                    Yg, _, _ = run(G, G, F, nc, lam)
                    Cg = chart(Yg)
                    r[f"Galerkin coupled flow lam={lam:g}"] = {"soft": metrics(A, Ah, Aih, T, T, G @ Yg, (G @ Yg).T),
                                                              **({"vertex": metrics(A, Ah, Aih, T, T, G[:, Cg], G[:, Cg].T)} if len(Cg) == nc else {})}
            res[f"nc={nc}"] = r
            print(eps, sm, nc, json.dumps(r), flush=True)
        out[f"eps={eps:g}, {sm}"] = res
        json.dump(out, open("results/coupled_flow_pg.json", "w"), indent=1)
