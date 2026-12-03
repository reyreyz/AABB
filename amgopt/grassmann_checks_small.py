"""Long Armijo runs on Phi = ||E^k||_F^2 on the Galerkin locus, n = 49 (grassmann.tex, Appendix B, test 5)."""
import sys, json; sys.argv=["x"]
exec(open("aniso_twogrid.py").read().split("results = {}")[0])
import numpy as np, jax, jax.numpy as jnp
from core import Hierarchy, to_dense
for N, kk in [(7, 4), (7, 2)]:
    H = Hierarchy(N, 2, eps=1.0); A, T = dense_parts(H)
    P0 = np.asarray(to_dense(H.Ppat[0], H.theta0["P"][0])); Aj, Tj = jnp.asarray(A), jnp.asarray(T)
    def Phi(P):
        W = P.T @ Aj; E = Tj - P @ jnp.linalg.solve(W @ P, W @ Tj)
        return jnp.sum(jnp.linalg.matrix_power(E, kk) ** 2)
    f_, g_ = jax.jit(Phi), jax.jit(jax.grad(Phi))
    P, eta, c = jnp.asarray(P0), 1.0, 0.1; f = float(f_(P)); L = 0.0; rec = []
    for j in range(40000):
        g = g_(P); g2 = float(jnp.sum(g * g)); eta = min(2 * eta, 1e8)
        while float(f_(P - eta * g)) > f - c * eta * g2: eta /= 2
        L += eta * np.sqrt(g2); P = P - eta * g; f = float(f_(P))
        if j + 1 in (1, 1000, 5000, 10000, 20000, 40000): rec.append((j + 1, f, np.sqrt(g2), L))
    print(N, kk, H.n, [tuple(float('%.4g' % v) for v in r) for r in rec], flush=True)
