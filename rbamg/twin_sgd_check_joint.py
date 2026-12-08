"""Joint (W, Z, V) check: matrix-free TwinE vs a dense reference
    P = [W; I], Q = Q0 + P Z, Q# = [I, -W], R = [V; I]^T, T_Q = I - Q Q# M A, P' = T_Q^k P,
    E = (I - P'(R A P')^{-1} R A) T_Q^k      and the twin identity  E = (I - Pi') Q K^k Q#,  K = Q# T_Q Q.
Also a finite-difference check of d/dtheta of the S2 loss along a random direction in (w, z, v)."""
import sys, numpy as np; sys.path.insert(0, '/home/user/AABB/rbamg')
import jax, jax.numpy as jnp, scipy.sparse as sp
from twin_sgd import TwinE
from twin_sgd_check import setup
from twin_robust import csr

def dense_E(T, th, A):
    n, F, C, nf, nc = T.n, np.asarray(T.F), np.asarray(T.C), T.nf, T.nc
    w, z = T.split(th); v = T.vpart(th)
    W = np.zeros((nf, nc)); W[np.asarray(T.wr), np.asarray(T.wc)] = w
    Z = np.zeros((nc, nf))
    if z is not None: Z[np.asarray(T.zr), np.asarray(T.zc)] = z
    V = np.zeros((nf, nc)); V[np.asarray(T.vr), np.asarray(T.vc)] = v
    SF = np.eye(n)[:, F]; SC = np.eye(n)[:, C]
    if T.vr is None: V = W
    P = SF @ W + SC; Q = SF + P @ Z; Qsh = SF.T - W @ SC.T; R = (SF @ V + SC).T
    if getattr(T, 'left_twin', False) == 'thm3':             # R' = R0 (I - A Q Q# M)^k
        R = R @ np.linalg.matrix_power(np.eye(n) - A @ Q @ Qsh @ np.diag(np.asarray(T.Dinv)), T.k)
    elif getattr(T, 'left_twin', False):                     # R' = (T~^k P_V)^T, T~ = I - Q~0 Q~# M A^T
        Tt = np.eye(n) - SF @ (SF.T - V @ SC.T) @ np.diag(np.asarray(T.Dinv)) @ A.T
        R = (np.linalg.matrix_power(Tt, T.k) @ (SF @ V + SC)).T
    TQ = np.eye(n) - Q @ Qsh @ np.diag(np.asarray(T.Dinv)) @ A
    TQk = np.linalg.matrix_power(TQ, T.k); Pp = TQk @ P
    Pi = Pp @ np.linalg.solve(R @ A @ Pp, R @ A)
    K = Qsh @ TQ @ Q
    return (np.eye(n) - Pi) @ TQk, (np.eye(n) - Pi) @ Q @ np.linalg.matrix_power(K, T.k) @ Qsh

if __name__ == '__main__':
    for prob in sys.argv[1].split(','):
        A0, C, F, pat, W0 = setup(prob, 15); A = A0.toarray()
        Zpat = csr(pat.T)                                                    # Z on the transposed W pattern (C x F)
        AT = csr(A0.T)
        from pyamg.strength import classical_strength_of_connection as soc
        lt = {'left': True, 'thm3': 'thm3'}.get(sys.argv[2], False) if len(sys.argv) > 2 else False
        T = TwinE(A0, F, C, pat, W0, k=2, Zpat=Zpat, Vpat=pat, V0=W0, left_twin=lt)
        rng = np.random.default_rng(0); th = T.th0.copy()
        th[:len(T.w0)] *= 1 + 0.3 * rng.standard_normal(len(T.w0))           # move away from the start in all blocks
        nz = len(T.zr); th[len(T.w0):len(T.w0) + nz] = 0.05 * rng.standard_normal(nz)
        th[-len(T.vr):] *= 1 + 0.3 * rng.standard_normal(len(T.vr))
        T.set_prec(th, 'auto')
        Ed, Etw = dense_E(T, th, A)
        Ef = jax.jit(jax.vmap(lambda u: T.E(jnp.array(th), u), in_axes=1, out_axes=1)); Em = np.array(Ef(jnp.eye(T.n)))
        Z = jax.random.rademacher(jax.random.PRNGKey(0), (T.n, 3), dtype=jnp.float64)
        f = jax.jit(lambda t: T.loss(t, Z, 'S2')); g = jax.grad(lambda t: T.loss(t, Z, 'S2'))(jnp.array(th))
        d = rng.standard_normal(len(th)); h = 1e-6
        fd = (f(jnp.array(th + h * d)) - f(jnp.array(th - h * d))) / (2 * h)
        gb = [float(g[:len(T.w0)] @ d[:len(T.w0)]), float(g[len(T.w0):len(T.w0) + nz] @ d[len(T.w0):len(T.w0) + nz]), float(g[-len(T.vr):] @ d[-len(T.vr):])]
        print('%-22s |theta|=%d (w %d, z %d, v %d)  |E-Edense|/|E| %.1e  twin identity %.1e  grad %.8e vs fd %.8e  (w,z,v parts %.2e %.2e %.2e)'
              % (prob, len(th), len(T.w0), nz, len(T.vr), np.linalg.norm(Em - Ed) / np.linalg.norm(Ed),
                 np.linalg.norm(Ed - Etw) / np.linalg.norm(Ed), float(g @ d), float(fd), *gb), flush=True)
