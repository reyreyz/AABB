"""Two-level test (n = 64^2, exact coarse solve, no filter): symmetric CR pre-smoothing T'_b T'_f against T'_f^2,
post-smoothing T_b T_f in both (AIR: C T'_b T'_f against C T'_f, no post), truncated and ideal transfers; rho(E) by power iteration.
The 12 pairs of the multilevel sample (tpt22_run.CASES).  usage: RBCYCLE=tpt RBTPT=theory python tg_symcr.py out.jsonl"""
import sys, json, numpy as np, scipy.sparse as sp
import ml_twin as MT, ml_twin_run as R, tg_tpt as TT, twogrid as TG
from tpt22_run import CASES
out = sys.argv[1]; m = 64
for fam, name, meth in CASES:
    g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); n = A.shape[0]; z = np.zeros(n); o = dict(fam=fam, prob=name, method=meth, m=m)
    lv = MT.twin_level(A, meth, np.ones(n), local=True); P, Rr = TT.ideal(A, lv)
    post = [] if meth == 'AIR' else [('a', 'f'), ('a', 'b')]
    for tr in ('sp', 'id'):
        l0 = dict(lv)
        if tr == 'id': l0['P'], l0['R'] = P, Rr
        T = MT.TwinML(A, meth, max_levels=2, afilt=0.0, lv0=l0)
        for lab, pre in (('ff', [('q', 'f')] * (1 if meth == 'AIR' else 2)), ('fb', [('q', 'f'), ('q', 'b')])):
            for L in T.L: L['pre'], L['post'] = pre, post
            o['%s_%s' % (lab, tr)] = float(TG.rho_power(lambda e: T.cycle(e, z), n, it=120, seed=1))
    open(out, 'a').write(json.dumps(o) + '\n'); print(meth, name, {k: round(v, 4) for k, v in o.items() if '_' in k}, flush=True)
