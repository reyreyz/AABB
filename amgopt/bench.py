"""Cost of one (objective + full gradient) evaluation: dense vs matrix-free. V(1,1), k=12."""
import time, sys
import numpy as np
import jax
import jax.numpy as jnp
from core import Hierarchy, make_E
from objective import make_objective, make_rr

k, r = 12, 16


def timeit(fn, reps=3):
    jax.block_until_ready(fn())                                     # compile
    t = time.time()
    for _ in range(reps):
        jax.block_until_ready(fn())
    return (time.time() - t) / reps


cases = [(15, 3), (31, 4), (63, 5), (127, 6), (255, 7), (511, 8)]
dense_max = int(sys.argv[1]) if len(sys.argv) > 1 else 63
print(f"{'n':>8} {'#params':>9} {'dense s/step':>13} {'matfree s/step':>15}")
for N, L in cases:
    H = Hierarchy(N, L)
    th = H.theta0
    npar = sum(v.size for v in jax.tree_util.tree_leaves(th))
    X, XT = make_E(H, "V", (1, 1), k=k)
    # matrix-free: one RR ascent step + value_and_grad of log||E^k V||_{S_p}
    f = make_objective(X, XT, 32.0)
    vg = jax.jit(jax.value_and_grad(f)); rr = jax.jit(make_rr(X, XT))
    V = jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(0), (H.n, r)))[0]
    tm = timeit(lambda: (rr(th, V), vg(th, V, None)))
    # dense: E = X1(I) (n cycles), E^k, sigma_1 by SVD, backprop through all of it
    td = float("nan")
    if N <= dense_max:
        X1, _ = make_E(H, "V", (1, 1), k=1, remat=False)
        I = jnp.eye(H.n)
        fd = lambda t: jnp.log(jnp.linalg.svd(jnp.linalg.matrix_power(X1(t, I), k), compute_uv=False)[0])
        vgd = jax.jit(jax.value_and_grad(fd))
        td = timeit(lambda: vgd(th), reps=1)
    print(f"{H.n:8d} {npar:9d} {td:13.3f} {tm:15.3f}", flush=True)
