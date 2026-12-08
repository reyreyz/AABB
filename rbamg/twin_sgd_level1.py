"""Finest-level two-grid test at larger n: which SGD schedule keeps control of rho(E)?
usage: python twin_sgd_level1.py out.jsonl m prob sched1,sched2 [blocks=WV]"""
import sys, json, time, numpy as np; sys.path.insert(0, '/home/user/AABB/rbamg')
import jax.numpy as jnp
from twin_sgd import TwinE, adam, adam_block
from twin_sgd_check import setup
from twin_robust import csr
from pyamg.strength import classical_strength_of_connection as soc
from pyamg.classical.interpolate import direct_interpolation
from pyamg.classical.split import RS
SCHED = {'S2pow': [('S2', 2, 400, 0.05), ('pow', 4, 200, 0.03)],                  # the multilevel 'ml' schedule
         'pow':   [('pow', 4, 400, 0.03), ('pow', 8, 200, 0.02)],                 # power objectives only
         'block': [('block', 4, 400, 0.03), ('block', 8, 200, 0.02)],
         'block16': [('block', 4, 400, 0.03, 16), ('block', 8, 200, 0.02, 16)]}   # wider tracked block             # saddle flow, tracked block V (Grassmann note 5, 11)
if __name__ == '__main__':
    out, m, prob, scheds = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4].split(',')
    blocks = sys.argv[5] if len(sys.argv) > 5 else 'WV'
    A0, C, F, pat, W0 = setup(prob, m)
    lt = 'thm3' if blocks.endswith('L') else False; blocks0 = blocks.rstrip('L')
    if blocks0 == 'WV':
        AT = csr(A0.T); spl = np.zeros(A0.shape[0], dtype=np.int32); spl[C] = 1
        V0 = csr(csr(direct_interpolation(AT, soc(AT, 0.25, norm='min'), spl))[F]); V0 = csr(V0.multiply(pat)) + 0 * pat
        mk = lambda: TwinE(A0, F, C, pat, W0, k=2, Vpat=pat, V0=V0, left_twin=lt)
    else: mk = lambda: TwinE(A0, F, C, pat, W0, k=2, left_twin=lt)
    for sc in scheds:
        T = mk(); th = T.th0; r0 = T.rho(jnp.array(th)); st = [r0]; rej = 0; t0 = time.time()
        for spec in SCHED[sc]:
            kind, mm, steps, lr = spec[:4]
            if kind == 'block':
                th, _, s = adam_block(T, th, m=mm, steps=steps, lr=lr, r=spec[4] if len(spec) > 4 else 4); rej += adam_block.nrej
            else:
                th, _, s = adam(T, th, kind=kind, m=mm, steps=steps, probes=4, lr=lr, refresh=50, verbose=False); rej += adam.nrej
            st.append(T.rho(jnp.array(th)))
        row = dict(prob=prob, m=m, n=T.n, blocks=blocks, sched=sc, rho_stages=st, rejected=rej, t=time.time() - t0)
        with open(out, 'a') as f: f.write(json.dumps(row) + '\n')
        print(prob, m, blocks, sc, 'rho stages', ['%.3f' % x for x in st], 'rejected', rej, '%.0fs' % row['t'], flush=True)
