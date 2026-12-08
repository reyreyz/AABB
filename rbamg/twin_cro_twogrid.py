"""CR-centric transfer operators on a sparsity pattern: dense two-grid study (JAX gradients, L-BFGS).

C/F split (RS), T = I - (2/3) D^{-1} A (Jacobi on ALL points, so K depends on W), P = [I; W] on pattern S (distance 2),
Q# = [-W I], K_W = T_ff - W T_cf (CR propagator), H_W = Q# T P, twin P' = P + Q sum_{l<k} K_W^l H_W, R = P^T,
E_twin = (I - P'(R A P')^{-1} R A) Q K_W^k Q#  (= the non-Markovian scheme N, twin identity).
Variants (all start from W0 = direct interpolation restricted to S):
  W0      : no optimization (the twin of the classical interpolation)
  CR      : min rho surrogate ||K_W^m||_F^{2/m}, m = 2,4,8          (pure CR rate)
  noise   : min ||Q K_W^k Q#||_F^2                                  (CR noise seen by the coarse grid)
  E       : min ||E_twin^m||_F^{2/m}, m = 2,4,8                    (CR inside the twin error: K_W^k sandwiched by (I-Pi') and Q, Q#)
usage: python twin_cro_twogrid.py m k out.jsonl prob1,prob2,..."""
import sys, json, time, numpy as np, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/user/AABB/rbamg')
import jax, jax.numpy as jnp; jax.config.update("jax_enable_x64", True)
from scipy.optimize import minimize
from joint_wz import Joint
from twin_amg_problems import ROBUST
from pyamg.strength import classical_strength_of_connection as soc
from pyamg.classical.split import RS
from pyamg.classical.interpolate import direct_interpolation
from twin_robust import distance_pattern, csr

def obj(J, name, m):
    if name == 'CR': return lambda x: jnp.sum(jnp.linalg.matrix_power(J.KH(x)[2], m) ** 2) ** (1.0 / m)
    if name == 'E': return lambda x: jnp.sum(jnp.linalg.matrix_power(J.EN(x), m) ** 2) ** (1.0 / m)
    def noise(x):
        W, Z, K, HW = J.KH(x); Qsh = jnp.hstack([-W, jnp.eye(J.nf)])
        return jnp.sum((jnp.linalg.matrix_power(K, J.k) @ Qsh) ** 2)        # ||Q K^k Q#||_F, Q = [0; I] isometric
    return noise

def fit(J, x0, name, maxiter=150):
    x = np.array(x0, float)
    for m in ((None,) if name == 'noise' else (2, 4, 8)):
        vg = jax.jit(jax.value_and_grad(obj(J, name, m)))
        x = minimize(lambda y: tuple(np.array(v, dtype=float) for v in vg(jnp.array(y))), x, jac=True, method='L-BFGS-B',
                     options=dict(maxiter=maxiter)).x
    return x

if __name__ == '__main__':
    m, k, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    for prob in sys.argv[4].split(','):
        A0 = ROBUST[prob](m if '3D' not in prob else max(5, round(m ** (2 / 3))))
        S = soc(A0, 0.25, norm='min'); spl = RS(S, second_pass=True)
        C, F = np.flatnonzero(spl == 1), np.flatnonzero(spl == 0); perm = np.concatenate([C, F]); nc = len(C)
        A = A0.toarray()[np.ix_(perm, perm)]; W0 = csr(csr(direct_interpolation(A0, S, spl))[F]).toarray()
        pat = distance_pattern(S, F, C, 2).toarray() > 0
        patW = [np.flatnonzero(pat[i]) for i in range(len(F))]; patZ = [np.array([], int) for _ in range(nc)]
        J = Joint(A, nc, k, patW, patZ, omega=2 / 3, restrict='gal')
        x0 = np.concatenate([W0[i, patW[i]] for i in range(len(F))])
        for name in ('W0', 'CR', 'noise', 'E'):
            t0 = time.time()
            x = x0 if name == 'W0' else fit(J, x0, name)
            K = np.array(J.KH(x)[2]); E = np.array(J.EN(x))
            row = dict(prob=prob, m=m, n=A.shape[0], nc=nc, k=k, v=name, rhoK=float(max(abs(np.linalg.eigvals(K)))),
                       rhoE=float(max(abs(np.linalg.eigvals(E)))), normE=float(np.linalg.norm(E, 2)),
                       nnzW=int(np.sum(np.abs(x) > 1e-12)), maxW=float(np.abs(x).max()), t=time.time() - t0)
            with open(out, 'a') as f: f.write(json.dumps(row) + '\n')
            print(prob, name, 'rhoK %.3f rhoE %.3f' % (row['rhoK'], row['rhoE']), flush=True)
