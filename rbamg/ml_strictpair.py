"""Strict pairing, V-cycle: same T on both sides (forward line-block GS), k = 2 per side.
  pyamg  : pyamg's P, R with T^2 before and after (AIR: T restricted to F-rows, 2 sweeps after) -- ml_theoryT_blk.py
  ours   : flowed P, R with T'^2 before and after, T' = P~P-bar + Q (Q-bar T Q) Q-bar realised as the CR sweep
           x <- x + Q M_ff Q^T (b - A x), M_ff = forward line-block GS on A_Q; NO sweeps on A (AIR: 2 sweeps after)
usage: python ml_strictpair.py out.jsonl m part nparts"""
import sys, os, json, time
import scipy.sparse as sp, ml_twin as MT, ml_twin_run as R
from ml_theoryT import CASES

if __name__ == '__main__':
    out, m, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
    for fam, name, meth in CASES[part::nparts]:
        if (fam, name, meth) in done: continue
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); o = dict(fam=fam, prob=name, method=meth, m=m); t0 = time.time()
        try:
            T = MT.TwinML(A, meth, max_coarse=50, local=True, afilt=0.005, fmode='galerkin')
            for lv in T.L:
                lv['pre'] = [] if meth == 'AIR' else [('q', 'f'), ('q', 'f')]      # T'^2 (AIR: no pre-smoothing, as pyamg)
                lv['post'] = [('q', 'f'), ('q', 'f')]
            o['qonly'] = dict(W=T.stats()['W']); o['qonly']['rho'], o['qonly']['its'] = MT.measure(T.cycle, A, it=80)
        except Exception as ex: o['err'] = repr(ex)[:200]
        o['t'] = time.time() - t0
        with open(out, 'a') as fh: fh.write(json.dumps(o) + '\n')
        print(json.dumps(o), flush=True)
