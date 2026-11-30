"""Checks: (a) cycle == explicit formula, (b) AD gradient == analytic adjoint formula,
(c) finite differences, (d) matrix-free norm == dense SVD."""
import numpy as np
import jax
import jax.numpy as jnp
from core import Hierarchy, make_E, to_dense
from objective import make_objective, sigma_max

rng = np.random.default_rng(0)


def dense(H, th, X):
    return np.asarray(X(th, jnp.eye(H.n)))


# (a)+(b): two-grid, nu=(1,1), R free --------------------------------------------------
H = Hierarchy(N=15, L=2)
th = jax.tree_util.tree_map(lambda v: v + 0.01 * jnp.asarray(rng.standard_normal(v.shape)), H.theta0)
k = 3
X1, _ = make_E(H, "V", (1, 1), k=1)
Xk, _ = make_E(H, "V", (1, 1), k=k)

A = np.asarray(to_dense(H.Ap0, jnp.asarray(H.Av0)))
P = np.asarray(to_dense(H.Ppat[0], th["P"][0])); R = np.asarray(to_dense(H.Rpat[0], th["R"][0]))
M1 = np.asarray(to_dense(H.Ap0, th["Mpre"][0])); M2 = np.asarray(to_dense(H.Ap0, th["Mpost"][0]))
I = np.eye(H.n); Ac = R @ A @ P
T1, T2 = I - M1 @ A, I - M2 @ A
Pi = I - P @ np.linalg.solve(Ac, R @ A)
E = T2 @ Pi @ T1                                                   # E = T2 Pi T1
print("(a) ||E_cycle - T2 Pi T1||        =", np.abs(dense(H, th, X1) - E).max())

V = rng.standard_normal((H.n, 4)); W = rng.standard_normal((H.n, 4))
phi = lambda t: jnp.sum(W * Xk(t, jnp.asarray(V)))                # phi = tr(W^T E^k V)
g = jax.grad(phi)(th)

# analytic adjoint:  x_t = E^t V,  y_{t+1} = (E^T)^{k-t-1} W
gP = np.zeros_like(P); gR = np.zeros_like(R); gM1 = np.zeros_like(M1); gM2 = np.zeros_like(M2)
for t in range(k):
    x = np.linalg.matrix_power(E, t) @ V
    y = np.linalg.matrix_power(E.T, k - t - 1) @ W
    a = T1 @ x                                                     # after pre-smoothing
    ec = np.linalg.solve(Ac, R @ A @ a)                            # coarse correction
    rho = A @ (a - P @ ec)                                         # residual after CGC = A Pi T1 x
    yb = T2.T @ y                                                  # adjoint through post-smoother
    zc = np.linalg.solve(Ac.T, P.T @ yb)                           # coarse adjoint
    yh = yb - A.T @ R.T @ zc                                       # Pi^T T2^T y
    gP -= yh @ ec.T; gR -= zc @ rho.T; gM1 -= yh @ (A @ x).T; gM2 -= y @ rho.T
mask = lambda pat, G: G[pat.rows, pat.cols]
for name, Gd, pat, ga in [("P", gP, H.Ppat[0], g["P"][0]), ("R", gR, H.Rpat[0], g["R"][0]),
                          ("Mpre", gM1, H.Ap0, g["Mpre"][0]), ("Mpost", gM2, H.Ap0, g["Mpost"][0])]:
    an = mask(pat, Gd)
    print(f"(b) grad_{name:5s} AD vs analytic rel.err =", np.abs(np.asarray(ga) - an).max() / np.abs(an).max())

# (c) FD on the actual objective, 4-level W-cycle, k=4 ----------------------------------
H = Hierarchy(N=31, L=4)
X, XT = make_E(H, "W", (1, 1), k=4)
f = make_objective(X, XT, p=16.0)
s, V = sigma_max(X, XT, H.theta0, H.n, iters=30, r=8)
g = jax.grad(f)(H.theta0, V, None)
D = jax.tree_util.tree_map(lambda v: jnp.asarray(rng.standard_normal(v.shape)), H.theta0)
dd = sum(float(jnp.vdot(a, b)) for a, b in zip(jax.tree_util.tree_leaves(g), jax.tree_util.tree_leaves(D)))
for h in [1e-4, 1e-5, 1e-6]:
    tp = jax.tree_util.tree_map(lambda a, b: a + h * b, H.theta0, D)
    tm = jax.tree_util.tree_map(lambda a, b: a - h * b, H.theta0, D)
    fd = (f(tp, V, None) - f(tm, V, None)) / (2 * h)
    print(f"(c) h={h:.0e}: FD {float(fd): .10e}  AD {dd: .10e}  rel {abs(float(fd)-dd)/abs(dd):.1e}")

# (d) matrix-free ||E^k||_2 vs dense SVD ------------------------------------------------
Xd = dense(H, H.theta0, X)
sv = np.linalg.svd(Xd, compute_uv=False)
print("(d) dense  sigma_1..4(E^k) =", sv[:4])
print("    matfree sigma_1..4     =", np.asarray(s[:4]))
