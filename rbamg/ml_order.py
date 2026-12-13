"""Placement (all 12 placements) -- was: placement of the A-sweep T relative to the CR sweeps T'^2 (k = 2), V-cycle and two-level, flowed P, R (galerkin filter).
  post  : T'^2, C, T          E = T C T'^2
  preTT : T'^2, T, C          E = C T T'^2      (T' first, then T)
  preT1 : T, T'^2, C          E = C T'^2 T      (cyclic permutation of 'post': same spectrum at two levels)
T = forward line-block GS on A ('a', 'f'), T' = forward line-block CR sweep on A_Q ('q', 'f').
usage: python ml_order.py out.jsonl m part nparts [levels]   (levels = 2: two-level with exact coarse solve)"""
import sys, os, json, time
import numpy as np, scipy.sparse as sp, ml_twin as MT, ml_twin_run as R
from ml_theoryT import CASES
import itertools
OPS = {'q': ('q', 'f'), 'a': ('a', 'f')}
# all 12 placements: application order of the three sweeps (qqa, qaq, aqq) x position of the coarse correction (0..3)
V = {}
for seq in ('qqa', 'qaq', 'aqq'):
    for c in range(4):
        V[seq[:c] + 'C' + seq[c:]] = ([OPS[x] for x in seq[:c]], [OPS[x] for x in seq[c:]])
# two-level classes: the cyclic order of (C, q, q, a); E = (post ops) C (pre ops) read right to left

if __name__ == '__main__':
    out, m, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    lev = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
    for fam, name, meth in CASES[part::nparts]:
        if (fam, name, meth) in done: continue
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); o = dict(fam=fam, prob=name, method=meth, m=m, levels=lev); t0 = time.time()
        try:
            T = MT.TwinML(A, meth, max_coarse=50, max_levels=lev, local=True, afilt=0.0 if lev == 2 else 0.005, fmode='galerkin')
            for v, (pre, post) in V.items():
                for L in T.L: L['pre'], L['post'] = list(pre), list(post)
                o[v] = dict(W=T.stats()['W']); o[v]['rho'], o[v]['its'] = MT.measure(T.cycle, A, it=120 if lev == 2 else 80)
        except Exception as ex: o['err'] = repr(ex)[:200]
        o['t'] = time.time() - t0
        with open(out, 'a') as fh: fh.write(json.dumps(o) + '\n')
        print(json.dumps(o), flush=True)
