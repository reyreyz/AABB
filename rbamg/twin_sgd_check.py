"""Correctness checks for twin_sgd.TwinE: (i) E matches the dense twin E_N (joint_wz.Joint) at W0,
(ii) directional derivative of the S2 loss vs central finite differences, (iii) rho(E) power estimate vs dense eigenvalues."""
import sys, numpy as np, time; sys.path.insert(0, '/home/user/AABB/rbamg')
import jax, jax.numpy as jnp
from twin_sgd import TwinE
from joint_wz import Joint
from twin_amg_problems import ROBUST
from pyamg.strength import classical_strength_of_connection as soc
from pyamg.classical.split import RS
from pyamg.classical.interpolate import direct_interpolation
from twin_robust import distance_pattern, csr

def setup(prob, m):
    A0 = csr(ROBUST[prob](m)); S = soc(A0, 0.25, norm='min'); spl = RS(S, second_pass=True)
    C, F = np.flatnonzero(spl == 1), np.flatnonzero(spl == 0)
    W0 = csr(csr(direct_interpolation(A0, S, spl))[F]); pat = distance_pattern(S, F, C, 2)
    W0 = csr(W0.multiply(pat)) + 0 * pat          # restrict to pattern (pattern contains direct interp support)
    return A0, C, F, pat, W0

if __name__ == '__main__':
    for prob in sys.argv[1].split(','):
        A0, C, F, pat, W0 = setup(prob, 15)
        T = TwinE(A0, F, C, pat, W0, k=2)
        perm = np.concatenate([C, F]); nc = len(C); Pm = np.eye(A0.shape[0])[perm]   # x_perm = Pm x
        r, c = pat.nonzero(); patW = [c[r == i] for i in range(len(F))]
        J = Joint(A0.toarray()[np.ix_(perm, perm)], nc, 2, patW, [np.array([], int)] * nc, omega=2 / 3, restrict='gal')
        x0 = np.concatenate([np.asarray(W0[[i]].toarray()).ravel()[patW[i]] for i in range(len(F))])
        assert np.allclose(x0, T.w0)
        EN = Pm.T @ np.array(J.EN(jnp.array(x0))) @ Pm
        Ef = jax.jit(jax.vmap(lambda z: T.E(jnp.array(T.w0), z), in_axes=1, out_axes=1))
        Emf = np.array(Ef(jnp.eye(A0.shape[0])))
        rel = np.linalg.norm(Emf - EN) / np.linalg.norm(EN)
        # gradient check
        Z = jax.random.rademacher(jax.random.PRNGKey(0), (T.n, 3), dtype=jnp.float64)
        f = jax.jit(lambda t: T.loss(t, Z, 'S2')); g = jax.grad(lambda t: T.loss(t, Z, 'S2'))(jnp.array(T.w0))
        d = np.random.default_rng(0).standard_normal(len(T.w0)); h = 1e-5
        fd = (f(jnp.array(T.w0 + h * d)) - f(jnp.array(T.w0 - h * d))) / (2 * h)
        g4 = jax.grad(lambda t: T.loss(t, Z, 'S4'))(jnp.array(T.w0)); f4 = jax.jit(lambda t: T.loss(t, Z, 'S4'))
        fd4 = (f4(jnp.array(T.w0 + h * d)) - f4(jnp.array(T.w0 - h * d))) / (2 * h)
        rd = max(abs(np.linalg.eigvals(EN))); rp = T.rho(jnp.array(T.w0))
        print('%-28s n=%4d  |E-EN|/|EN|=%.1e  grad S2 %.6e vs fd %.6e  S4 %.6e vs %.6e  rho dense %.4f power %.4f'
              % (prob, T.n, rel, float(g @ d), float(fd), float(g4 @ d), float(fd4), rd, rp), flush=True)
