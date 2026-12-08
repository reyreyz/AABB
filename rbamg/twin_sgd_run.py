"""SGD on ||E||_p over the distance-2 pattern, small problems vs the dense E-optimum (results_twin_cro_twogrid.jsonl).
usage: python twin_sgd_run.py m out.jsonl prob1,prob2  [schedules, default main]  [blocks: W | WV | WZV, default W]
blocks: W   = W on the distance-2 pattern S, R = P^T (Galerkin)
        WV  = W and V jointly, R = [V; I]^T with V on S, started at V = W0 (i.e. from Galerkin)
        WZV = W, V and the complement feedback Z (Q = Q0 + P Z, Z on S^T, started at 0)
        ...L suffix (WL, WVL, WZVL): R is the Petrov-Galerkin left twin of Theorem 3, R' = R0 (I - A Q Q# M)^k, R0 = [V; I]^T (R'A = R0 A T_Q^k);
        WL ties V = W (for SPD A: A_c = P'^T A P', the Galerkin locus of the twin coarse space)"""
from twin_robust import csr
import sys, json, time, numpy as np; sys.path.insert(0, '/home/user/AABB/rbamg')
import jax.numpy as jnp
from twin_sgd import TwinE, adam
from twin_sgd_check import setup

SCHED = {'S2': [('S2', 2, 3000, 0.05)], 'S4': [('S4', 2, 1000, 0.05)],                    # (objective, power, steps, lr)
         'main': [('S2', 2, 1000, 0.05), ('pow', 4, 600, 0.03), ('pow', 8, 400, 0.02)]}  # Schatten-2 warm start, then rho surrogates

if __name__ == '__main__':
    m, out, probs = int(sys.argv[1]), sys.argv[2], sys.argv[3].split(',')
    scheds = sys.argv[4].split(',') if len(sys.argv) > 4 else ['main']
    blocks = sys.argv[5] if len(sys.argv) > 5 else 'W'
    scaling = sys.argv[6] if len(sys.argv) > 6 else 'global'
    for prob in probs:
        A0, C, F, pat, W0 = setup(prob, m)
        kw = {} if blocks in ('W', 'WL') else dict(Vpat=pat, V0=W0, **({'Zpat': csr(pat.T)} if 'Z' in blocks else {}))
        if blocks.endswith('L'): kw['left_twin'] = 'thm3'          # R' = (T~_Q^k P_V)^T  (Petrov-Galerkin left twin, Theorem 3)
        T = TwinE(A0, F, C, pat, W0, k=2, **kw)
        r0 = T.rho(jnp.array(T.th0)); print(prob, 'n', T.n, '|S|', len(T.w0), 'rho W0 %.4f' % r0, flush=True)
        for sc in scheds:
            T.set_prec(T.th0, 'auto'); th = T.th0; t0 = time.time(); spt = []
            best, rho_st, nrej = (r0, T.th0), [r0], 0
            for kind, mm, steps, lr in SCHED[sc]:
                th, hist, s = adam(T, th, kind=kind, m=mm, steps=steps, probes=4, lr=lr, log_every=100, refresh=50, verbose=False, scaling=scaling)
                spt.append(s); rho_st.append(T.rho(jnp.array(th))); nrej = nrej + adam.nrej          # O(n) power estimate after each stage
                if rho_st[-1] < best[0]: best = (rho_st[-1], th)
            rho = rho_st[-1]                                                  # raw: last iterate
            np.savez('/tmp/claude-0/-home-user-AABB/72d75a69-cd12-59c4-ba81-ce7a8de908cb/scratchpad/th_%s_%s_%s_%s.npz' % (prob.split()[0], m, blocks, scaling), th=th, best=best[1])
            row = dict(prob=prob, m=m, n=T.n, nnz=len(T.th0), blocks=blocks, scaling=scaling, sched=sc, rho0=r0, rho=rho, rho_stages=rho_st, rho_safe=best[0], rejected=nrej, t=time.time() - t0, s_per_step=float(np.mean(spt)),
                       maxW=float(np.abs(th).max()), dW=float(np.linalg.norm(th - T.th0) / np.linalg.norm(T.th0)))
            with open(out, 'a') as f: f.write(json.dumps(row) + '\n')
            print('  %-6s rho %.4f -> %.4f   %.0fs (%.3fs/step)  |dW|/|W0| %.2f' % (sc, r0, rho, row['t'], row['s_per_step'], row['dW']), flush=True)
