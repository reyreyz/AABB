"""Sparse optimisation on the anisotropic two-grid problem with history of the convergence measures of E.

For each (BC, eps, variant): every 100 Adam steps record c_12 = ||E^12||_2^(1/12), rho(E), ||E||_2 (dense,
for checking only) and the objective; save the final parameters for spectra (grassmann.tex, Appendix C).
"""
import json, sys, time
import numpy as np
sys.argv, _a = sys.argv[:1], sys.argv
exec(open("aniso_twogrid.py").read().split("results = {}")[0])
sys.argv = _a
import jax
import jax.numpy as jnp
from core import Hierarchy, make_E
from objective import optimise

K, ITERS, EVERY = 12, 1500, 100
VAR = {"P,R,M": (False, ("Mpost",)), "R=P^T,M": (True, ("Mpost",))}
out = {}
for bc, N in [("dirichlet", 31), ("periodic", 32)]:
    for eps in [1.0, 0.1, 0.01, 0.001]:
        for vname, (tie, frz) in VAR.items():
            H = Hierarchy(N, 2, eps=eps, bc=bc, shift=1e-6 if bc == "periodic" else 0.0,
                          normalize_P=(bc == "periodic"), tie_R=tie)
            Xk, XTk = make_E(H, "V", (1, 0), k=K)
            X1 = jax.jit(make_E(H, "V", (1, 0), k=1, remat=False)[0])
            I = jnp.eye(H.n); hist = []

            def measures(th):
                E = np.asarray(X1(th, I))
                return (float(np.linalg.norm(np.linalg.matrix_power(E, K), 2) ** (1 / K)),
                        float(np.abs(np.linalg.eigvals(E)).max()), float(np.linalg.norm(E, 2)))

            def cb(it, th, val, s):
                hist.append((it, val) + measures(th))
            t0 = time.time()
            th, _, _ = optimise(Xk, XTk, H.theta0, H.n, r=16, p=2.0, n_probe=8, iters=ITERS, lr=3e-3,
                                seed=0, freeze=frz, log_every=EVERY, callback=cb)
            tag = f"{bc}_eps{eps:g}_{vname}"
            out[tag] = {"it": [h[0] for h in hist], "f": [h[1] for h in hist], "c12": [h[2] for h in hist],
                        "rho": [h[3] for h in hist], "normE": [h[4] for h in hist], "time": time.time() - t0}
            np.savez_compressed(f"results/sparse_{tag.replace(',', '').replace('=', '').replace('^', '')}.npz",
                                **{f"{key}{l}": np.asarray(v) for key, vs in th.items() for l, v in enumerate(vs)})
            print(f"{tag:32s} c12 {hist[0][2]:.3f}->{hist[-1][2]:.3f}  rho {hist[0][3]:.3f}->{hist[-1][3]:.3f}"
                  f"  ||E|| {hist[0][4]:.2f}->{hist[-1][4]:.2f}  {time.time()-t0:.0f}s", flush=True)
            json.dump(out, open("results/aniso_sparse_history.json", "w"), indent=1)
