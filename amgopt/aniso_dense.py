"""Lift the sparsity constraints: dense P (n x nc) and dense R, smoother T fixed (paper setting).

R enters only through W := R A (nc x n), so optimise (P, W) directly:
    E = Pi T,   Pi = I - P (W P)^{-1} W,   X = E^k.
Same saddle method as method.tex (Rayleigh-Ritz on V, Danskin gradient, Adam + safeguard).
References: k=1 optimum (paper 5.1, c_1 = sigma_{nc+1}(T)) and the k-cycle lower bound
    min ||E^k||_2 >= sigma_{nc k+1}(T^k)        (paper 4.13).
Dense M is not optimised: M = A^{-1} gives T = 0 trivially.
"""
import argparse, json, time, sys
import numpy as np
import jax
import jax.numpy as jnp
from core import Hierarchy, make_E, to_dense, spmm
from objective import optimise

sys.argv, _argv = sys.argv[:1], sys.argv                      # reuse helpers from the sparse study
exec(open(__file__.replace("aniso_dense.py", "aniso_twogrid.py")).read().split("results = {}")[0])
sys.argv = _argv

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, nargs=2, default=[31, 32])
ap.add_argument("--eps", type=float, nargs="+", default=[1.0, 0.1, 0.01, 0.001])
ap.add_argument("--k", type=int, nargs="+", default=[12]); ap.add_argument("--J", type=int, default=24)
ap.add_argument("--iters", type=int, default=1500); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--init", nargs="+", default=["opt", "bilinear"])
ap.add_argument("--bc", nargs="+", default=["dirichlet", "periodic"])
ap.add_argument("--shift", type=float, default=1e-6); ap.add_argument("--out", default="aniso_dense.json")
ap.add_argument("--theta_dir", default=".")
a = ap.parse_args()


def make_X_dense(H, k):
    Ap, Av, Mv = H.Ap0, jnp.asarray(H.Av0), H.theta0["Mpre"][0]
    Tmul = lambda Y: Y - spmm(Ap, Mv, spmm(Ap, Av, Y))        # T Y = Y - M A Y   (sparse)

    def E1(P, W, G, V):
        TV = Tmul(V)
        return TV - P @ (G @ (W @ TV))                         # (I - P (WP)^{-1} W) T V

    E1c = jax.checkpoint(E1)

    def X(th, V):
        P, W = th["P"][0], th["W"][0]
        G = jnp.linalg.inv(W @ P)                              # (WP)^{-1}, once per evaluation
        return jax.lax.fori_loop(0, k, lambda i, Y: E1c(P, W, G, Y), V)   # E^k V

    def XT(th, U):
        _, vjp = jax.vjp(lambda V: X(th, V), jnp.zeros_like(U))
        return vjp(U)[0]                                       # (E^k)^T U
    return X, XT


def E_dense(T, P, W):
    return T - P @ np.linalg.solve(W @ P, W @ T)


results = {}
for bc in a.bc:
    N = a.N[0] if bc == "dirichlet" else a.N[1]
    for eps in a.eps:
        H = Hierarchy(N, 2, eps=eps, bc=bc, shift=a.shift if bc == "periodic" else 0.0)
        A, T = dense_parts(H)
        n, nc = H.n, H.Ppat[0].shape[1]
        U, _, _ = np.linalg.svd(T)
        sT = {k: np.linalg.svd(np.linalg.matrix_power(T, k), compute_uv=False) for k in a.k}
        P0 = np.asarray(to_dense(H.Ppat[0], H.theta0["P"][0]))
        inits = {"opt": (U[:, :nc], U[:, :nc].T),              # k=1 optimum: P = U, W = R A = U^T
                 "bilinear": (P0, P0.T @ A)}                   # bilinear, R = P^T  ->  W = P^T A
        tag = f"{bc}_eps{eps:g}"
        res = {"n": n, "nc": nc}
        for k in a.k:
            lb = sT[k][nc * k] if nc * k < n else 0.0
            res[f"lower bound k={k}"] = float(lb)
            X, XT = make_X_dense(H, k)
            for ini in a.init:
                P, W = inits[ini]
                th0 = {"P": [jnp.asarray(P)], "W": [jnp.asarray(W)]}
                t0 = time.time()
                th, _, hist = optimise(X, XT, th0, n, r=16, p=2.0, n_probe=8, iters=a.iters, lr=a.lr)
                Ed = E_dense(T, np.asarray(th["P"][0]), np.asarray(th["W"][0]))
                c, rho = rates(Ed, a.J)
                res[f"dense k={k} init={ini}"] = [c.tolist(), rho]
                np.savez_compressed(f"{a.theta_dir}/dense_{tag}_k{k}_{ini}.npz",
                                    P=np.asarray(th["P"][0]), W=np.asarray(th["W"][0]))
                res[f"dense k={k} init={ini} time"] = time.time() - t0
                print(f"{tag:22s} k={k:2d} init={ini:8s}: c1={c[0]:.3f} c{k}={c[k-1]:.3e} "
                      f"c12={c[11]:.3e} rho={rho:.3e}  ||E^k||={c[k-1]**k:.2e}  "
                      f"bound={lb:.1e}  {time.time()-t0:.0f}s", flush=True)
        results[tag] = res
        json.dump(results, open(a.out, "w"), indent=1)
