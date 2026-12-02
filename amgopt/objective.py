"""Cheap objectives for ||E^k|| and the saddle-point optimiser.

    ||X||_2        = max_{V^T V = I_r} sigma_1(X V)
    ||X||_{S_p}^p  >= || X V ||_{S_p}^p  for every orthonormal V (interlacing), equality at the
                      top-r right singular vectors when sigma_{r+1:} = 0.
Hence   min_theta ||X(theta)||  ~  min_theta max_V  f(theta, V),   f = log ||X(theta) V||_{S_p}.
Ascent in V   : one Rayleigh-Ritz step on span[V, X^T X V]     (warm-started, 3 sweeps of k cycles)
Descent in th : grad_theta f(theta, V) with V frozen (Danskin)  (reverse mode, ~3 sweeps)
Frobenius / even Schatten-p: Hutch++-type unbiased estimate with V as deflation.
"""
import jax
import jax.numpy as jnp
import numpy as np


def logsp(s2, p):
    """log ||.||_{S_p} from squared singular values s2 (stable for large p)."""
    s2 = jnp.clip(s2, 1e-300)
    m = jax.lax.stop_gradient(jnp.max(s2))                     # exact identity for any m > 0
    return 0.5 * jnp.log(m) + jnp.log(jnp.sum((s2 / m) ** (p / 2))) / p


def make_objective(X, XT, p, n_probe=0):
    """p = 'inf'-like large float  -> smoothed 2-norm on the tracked block (no probes).
       p = 2, 4, 6 ...            -> unbiased (deflated Hutchinson) Schatten-p, n_probe probes."""
    q = None if n_probe == 0 else int(p) // 2

    def H(th, V):
        """H with H^T H = (X^T X)^q :  q odd -> X B^{(q-1)/2},  q even -> B^{q/2}."""
        Y = V
        for _ in range(q // 2):
            Y = XT(th, X(th, Y))
        return X(th, Y) if q % 2 else Y

    def f(th, V, Z):
        if n_probe == 0:
            Y = X(th, V)                                           # Y = E^k V
            return logsp(jnp.linalg.eigvalsh(Y.T @ Y), p)          # log ||E^k V||_{S_p}
        Zq = Z - V @ (V.T @ Z)                                     # Q z, Q = I - V V^T
        top = jnp.sum(H(th, V) ** 2)                               # tr(V^T B^q V)
        tail = jnp.sum(H(th, Zq) ** 2) / Z.shape[1]                # E||H Q z||^2 = tr(Q B^q Q)
        return jnp.log(top + tail) / p                             # log ||E^k||_{S_p}

    return f


def make_rr(X, XT):
    def rr(th, V):
        """One Rayleigh-Ritz step for the top-r right singular subspace of X."""
        r = V.shape[1]
        BV = XT(th, X(th, V))                                      # (X^T X) V
        Z, _ = jnp.linalg.qr(jnp.concatenate([V, BV], 1))          # basis of span[V, BV]
        _, s, Wt = jnp.linalg.svd(X(th, Z), full_matrices=False)   # X Z = U S W^T
        return Z @ Wt[:r].T, s[:r]                                 # V <- Z W_{:,1:r}, Ritz sigmas
    return rr


def sigma_max(X, XT, th, n, iters=60, r=4, seed=1):
    """Accurate ||X||_2 (and top Ritz values) for reporting."""
    rr = jax.jit(make_rr(X, XT))
    V = jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(seed), (n, r)))[0]
    for _ in range(iters):
        V, s = rr(th, V)
    return s, V


# ----------------------------------------------------------------------------
# Adam (per-parameter scaling suits mixed P/R/M magnitudes)
# ----------------------------------------------------------------------------
def adam_init(th):
    z = jax.tree_util.tree_map(jnp.zeros_like, th)
    return {"m": z, "v": z, "t": 0}


def adam_step(th, g, st, lr, b1=0.9, b2=0.999, eps=1e-12):
    t = st["t"] + 1
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, st["m"], g)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, st["v"], g)
    th = jax.tree_util.tree_map(
        lambda x, m, v: x - lr * (m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + eps), th, m, v)
    return th, {"m": m, "v": v, "t": t}


def optimise(X, XT, th, n, r=16, p=32.0, n_probe=0, iters=500, lr=3e-3, rr_per_step=1,
             warm=20, seed=0, log_every=50, callback=None, tol=0.05, resample=25, freeze=()):
    """min_theta max_V f(theta, V): alternate Rayleigh-Ritz ascent and Adam descent.
    Safeguard: a step that raises f by > tol (in log) is undone and the step size halved
    (backtracking on the Adam direction). Probes Z are held fixed for `resample` steps so
    that f-values are comparable within a block (sample-average approximation).
    freeze: parameter groups held fixed (e.g. ("Mpre", "Mpost") to optimise P, R only)."""
    f = make_objective(X, XT, p, n_probe)
    vg = jax.jit(jax.value_and_grad(f))
    rr = jax.jit(make_rr(X, XT))
    key = jax.random.PRNGKey(seed)
    V = jnp.linalg.qr(jax.random.normal(key, (n, r)))[0]
    for _ in range(warm):                                          # converge V once
        V, s = rr(th, V)
    st, hist, prev, scale, Z = adam_init(th), [], None, 1.0, None
    for it in range(iters):
        for _ in range(rr_per_step):                               # track V(theta)
            V, s = rr(th, V)
        if n_probe and it % resample == 0:
            key, sk = jax.random.split(key)
            Z, prev = jax.random.normal(sk, (n, n_probe)), None    # new probes: reset comparison
        val, g = vg(th, V, Z)                                      # Danskin gradient
        g = {key: ([jnp.zeros_like(x) for x in gs] if key in freeze else gs) for key, gs in g.items()}
        if prev is not None and not (val <= prev[0] + tol):        # uphill or non-finite:
            val, g, th, st, V, s = prev                            #   undo it
            scale *= 0.5                                           #   and halve the step
        else:
            scale = min(1.0, 1.25 * scale)
        prev = (val, g, th, st, V, s)
        lr_t = lr * scale * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * it / iters)))  # cosine decay
        th, st = adam_step(th, g, st, lr_t)
        hist.append((it, float(val), float(s[0])))
        if callback and (it % log_every == 0 or it == iters - 1):
            callback(it, th, float(val), np.asarray(s))
    return th, V, hist
