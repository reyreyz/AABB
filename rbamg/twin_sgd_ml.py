"""Multilevel twin hierarchy with W optimized level by level by O(n) SGD on ||E||_p (twin_sgd.TwinE), vs the W0 twin.
Level l: RS split of A_l, W0 = direct interpolation on the distance-2 pattern, M = (2/3) D^{-1} on all points,
    T_Q = I - Q Q# M A (Q = [I_F; 0], Q# = [I_F, -W]),  P' = T_Q^k P,  A_{l+1} = P^T A_l P'.
Cycle (error propagator = the twin two-grid E on each level, recursively):
    x <- x + Q Q# M (b - A x)   (k times)   ;   x <- x + P' cycle_{l+1}(P^T (b - A x))
Stationary factor and GMRES(preconditioned by one cycle) iterations to 1e-8.
usage: python twin_sgd_ml.py out.jsonl m prob1,prob2 [variants=W0,S2,pow,main] [gal|pg] [droptol]
  gal: R = P^T;  gall: R = P'_L^T left twin with V = W;  pgl: Theorem 3 left twin R' = R0 (I - A Q Q# M)^k, R0 = [V; I]^T, V optimized;  pg: R = [V; I]^T with V on the same pattern, started at direct interpolation of A^T and optimized jointly with W"""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/user/AABB/rbamg')
from twin_sgd import TwinE, adam, adam_block
import jax.numpy as jnp
from twin_amg_problems import ROBUST
from pyamg.strength import classical_strength_of_connection as soc
from pyamg.classical.split import RS
from pyamg.classical.interpolate import direct_interpolation
from twin_robust import distance_pattern, csr
import twin_setup_kernels as K
K.LUMP = True

SCHED = {'W0': [], 'S2': [('S2', 2, 400, 0.05)], 'pow': [('S2', 2, 200, 0.05), ('pow', 4, 200, 0.03)],
         'ml': [('S2', 2, 400, 0.05), ('pow', 4, 200, 0.03)],                     # fails at n~4e3: S2 stage drives rho 0.11 -> 0.97
         'mlpow': [('pow', 4, 400, 0.03), ('pow', 8, 200, 0.02)],                # power objectives only (keeps control of rho)
         'mlblock': [('block', 4, 200, 0.03, 8), ('block', 8, 100, 0.02, 8)],      # saddle flow, r = 8
         'main': [('S2', 2, 600, 0.05), ('pow', 4, 300, 0.03), ('pow', 8, 200, 0.02)]}

class Lev: pass

def build(A, variant, k=2, omega=2 / 3, nmin=300, log=print, pg=False, droptol=0.1, left=False, acdrop=0.0):
    levs = []
    while A.shape[0] > nmin:
        A = csr(A); S = soc(A, 0.25, norm='min'); spl = RS(S, second_pass=True)
        C, F = np.flatnonzero(spl == 1), np.flatnonzero(spl == 0)
        if len(C) == 0 or len(F) == 0: break
        pat = distance_pattern(S, F, C, 2); W0 = csr(csr(direct_interpolation(A, S, spl))[F]); W0 = csr(W0.multiply(pat)) + 0 * pat
        if pg:                                                  # R = [V; I]^T, V0 = direct interpolation of A^T on the same pattern
            AT = csr(A.T); V0 = csr(csr(direct_interpolation(AT, soc(AT, 0.25, norm='min'), spl))[F]); V0 = csr(V0.multiply(pat)) + 0 * pat
            T = TwinE(A, F, C, pat, W0, k=k, omega=omega, Vpat=pat, V0=V0, left_twin='thm3' if left else False)
        else: T = TwinE(A, F, C, pat, W0, k=k, omega=omega, left_twin='thm3' if left else False)
        th = T.th0; t0 = time.time()
        for spec in SCHED[variant]:
            kind, m, steps, lr = spec[:4]
            if kind == 'block':                                  # saddle flow with a tracked block V (r = spec[4])
                th, _, _ = adam_block(T, th, m=m, steps=steps, lr=lr, r=spec[4] if len(spec) > 4 else 4)
            else:
                th, _, _ = adam(T, th, kind=kind, m=m, steps=steps, probes=4, lr=lr, refresh=50, verbose=False)
        rr = (None, None)
        if SCHED[variant]:                                       # safeguard: O(n) power estimates of the level two-grid rho(E)
            rr = (T.rho(jnp.array(T.th0)), T.rho(jnp.array(th)))
            if rr[1] > rr[0]: th = T.th0
        L = Lev(); L.rr = rr; L.A, L.F, L.C, L.k = A, F, C, k; L.Dinv = omega / A.diagonal(); L.topt = time.time() - t0
        n, nf, nc = A.shape[0], len(F), len(C); r, c = pat.nonzero()
        W = sp.csr_array((th[:len(r)], (r, c)), shape=(nf, nc))
        SF = sp.csr_array((np.ones(nf), (F, np.arange(nf))), shape=(n, nf)); SC = sp.csr_array((np.ones(nc), (C, np.arange(nc))), shape=(n, nc))
        L.P = csr(SF @ W + SC); L.Qsh = csr(SF.T - W @ SC.T); L.SF = SF
        Pp = L.P
        for _ in range(k): Pp = K.row_drop(csr(Pp - SF @ (L.Qsh @ (sp.diags_array(L.Dinv) @ (A @ Pp)))), droptol)   # lumped in-sweep truncation
        L.Pp = csr(Pp)
        Vm = sp.csr_array((th[len(r):], (r, c)), shape=(nf, nc)) if pg else W
        Rt = csr(SF @ Vm + SC)
        if left:                                                 # Theorem 3 left twin: R'^T = (I - M Q#^T Q^T A^T)^k R0^T, same lumped truncation
            for _ in range(k): Rt = K.row_drop(csr(Rt - sp.diags_array(L.Dinv) @ (L.Qsh.T @ (SF.T @ (A.T @ Rt)))), droptol)
        L.R = csr(csr(Rt).T)
        levs.append(L)
        A = csr(L.R @ (A @ Pp)); A.eliminate_zeros()
        if acdrop > 0: A = csr(K.row_drop(A, acdrop))         # non-Galerkin: lumped dropping of A_c (row sums kept)
        log('    level n=%d nc=%d nnz(A)=%d nnz(P\')=%d  opt %.0fs  two-grid rho %s' % (n, nc, levs[-1].A.nnz, Pp.nnz, L.topt, rr))
    return levs, spla.splu(sp.csc_matrix(A))

def cycle(levs, lu, l, b):
    if l == len(levs): return lu.solve(b)
    L = levs[l]; x = np.zeros_like(b)
    for _ in range(L.k): x = x + L.SF @ (L.Qsh @ (L.Dinv * (b - L.A @ x)))
    return x + L.Pp @ cycle(levs, lu, l + 1, L.R @ (b - L.A @ x))

def evaluate(A, levs, lu, seed=0):
    n = A.shape[0]; rng = np.random.default_rng(seed)
    x = rng.standard_normal(n); r0 = np.linalg.norm(x); hist = []
    for it in range(60):                                            # stationary on Ax = 0
        x = x - cycle(levs, lu, 0, A @ x); hist.append(np.linalg.norm(x))
        if hist[-1] < 1e-10 * r0 or not np.isfinite(hist[-1]): break
    j = len(hist); fac = (hist[-1] / hist[j // 2 - 1]) ** (1 / (j - j // 2)) if j > 3 else np.nan
    b = A @ rng.standard_normal(n); its = [0]
    M = spla.LinearOperator(A.shape, matvec=lambda v: cycle(levs, lu, 0, v))
    spla.gmres(A, b, M=M, rtol=1e-8, restart=50, maxiter=4, callback=lambda _: its.__setitem__(0, its[0] + 1), callback_type='pr_norm')
    opc = (sum(L.A.nnz for L in levs) + (levs[-1].R @ levs[-1].A @ levs[-1].Pp).nnz) / A.nnz
    return float(fac), its[0], float(opc)

if __name__ == '__main__':
    out, m, probs = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(',')
    variants = sys.argv[4].split(',') if len(sys.argv) > 4 else ['W0', 'S2', 'pow']
    pg = len(sys.argv) > 5 and sys.argv[5] in ('pg', 'pgl'); left = len(sys.argv) > 5 and sys.argv[5] in ('gall', 'pgl')
    dt = float(sys.argv[6]) if len(sys.argv) > 6 else 0.1
    for prob in probs:
        A = csr(ROBUST[prob](m))
        for v in variants:
            print(prob, v, flush=True); t0 = time.time()
            levs, lu = build(A, v, log=lambda s: print(s, flush=True), pg=pg, droptol=dt, left=left); fac, its, opc = evaluate(A, levs, lu)
            row = dict(prob=prob, m=m, n=A.shape[0], v=v, pg=pg, left=left, droptol=dt, nlev=len(levs) + 1, level_rho=[L.rr for L in levs], fac=fac, gmres=its, opc=opc, t=time.time() - t0)
            with open(out, 'a') as f: f.write(json.dumps(row) + '\n')
            print('  %-4s levels %d  stationary factor %.3f  GMRES its %d  op.complexity %.2f  (%.0fs)' % (v, row['nlev'], fac, its, opc, row['t']), flush=True)
