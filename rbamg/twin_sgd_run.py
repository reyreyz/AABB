"""SGD on ||E||_p over the distance-2 pattern, small problems vs the dense E-optimum (results_twin_cro_twogrid.jsonl).
usage: python twin_sgd_run.py m out.jsonl prob1,prob2  [schedules, default main]"""
import sys, json, time, numpy as np; sys.path.insert(0, '/home/user/AABB/rbamg')
import jax.numpy as jnp
from twin_sgd import TwinE, adam
from twin_sgd_check import setup

SCHED = {'S2': [('S2', 2, 3000, 0.05)], 'S4': [('S4', 2, 1000, 0.05)],                    # (objective, power, steps, lr)
         'main': [('S2', 2, 1000, 0.05), ('pow', 4, 600, 0.03), ('pow', 8, 400, 0.02)]}  # Schatten-2 warm start, then rho surrogates

if __name__ == '__main__':
    m, out, probs = int(sys.argv[1]), sys.argv[2], sys.argv[3].split(',')
    scheds = sys.argv[4].split(',') if len(sys.argv) > 4 else ['main']
    for prob in probs:
        A0, C, F, pat, W0 = setup(prob, m); T = TwinE(A0, F, C, pat, W0, k=2)
        r0 = T.rho(jnp.array(T.th0)); print(prob, 'n', T.n, '|S|', len(T.w0), 'rho W0 %.4f' % r0, flush=True)
        for sc in scheds:
            T.set_prec(T.th0, 'auto'); th = T.th0; t0 = time.time(); spt = []
            for kind, mm, steps, lr in SCHED[sc]:
                th, hist, s = adam(T, th, kind=kind, m=mm, steps=steps, probes=4, lr=lr, log_every=100, refresh=50, verbose=False)
                spt.append(s)
            rho = T.rho(jnp.array(th))
            row = dict(prob=prob, m=m, n=T.n, nnz=len(T.w0), sched=sc, rho0=r0, rho=rho, t=time.time() - t0, s_per_step=float(np.mean(spt)),
                       maxW=float(np.abs(th).max()), dW=float(np.linalg.norm(th - T.th0) / np.linalg.norm(T.th0)))
            with open(out, 'a') as f: f.write(json.dumps(row) + '\n')
            print('  %-6s rho %.4f -> %.4f   %.0fs (%.3fs/step)  |dW|/|W0| %.2f' % (sc, r0, rho, row['t'], row['s_per_step'], row['dW']), flush=True)
