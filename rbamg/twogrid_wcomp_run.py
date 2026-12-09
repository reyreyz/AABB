"""Aggregation twins with the sqrt(diag A)-weighted complement (Phi_a = w_a^T, w = diag(A)^(1/2)), exact limit transfers,
same smoother rules as the final r0 twins (symmetric A: p p | p p; nonsymmetric: p q_b | q_b p).
usage: python twogrid_wcomp_run.py out.jsonl m [families]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP, twogrid_wcomp as WC
out, m = sys.argv[1], int(sys.argv[2]); fams = sys.argv[3].split('|') if len(sys.argv) > 3 and sys.argv[3] else None
PB = ([('p', 'f')] * 2, [('p', 'f')] * 2); CR = ([('p', 'f'), ('q', 'b')], [('q', 'b'), ('p', 'f')])
done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
for fam, P in PP.FAMILIES.items():
    if fams and fam not in fams: continue
    if not fams and fam[:2] in ('F8', 'F9'): continue
    for name, g, kw in P:
        A = sp.csr_matrix(g(m, **kw)); sym = bool(abs(A - A.T).max() <= 1e-12 * abs(A).max())
        for meth in ('SA', 'UA', 'PW'):
            if (fam, name, meth) in done: continue
            t0 = time.time(); o = dict(fam=fam, prob=name, m=m, method=meth, sym=sym)
            try:
                ml = TG.ml_E(A, meth)
                if meth == 'PW': Agg = sp.csr_matrix(ml.levels[0].P); Agg.data[:] = 1
                else: Agg = sp.csr_matrix(ml.levels[0].AggOp)
                Q, P0, R0, qa = WC.complement_w(A, Agg, np.sqrt(np.abs(A.diagonal())))
                o['rho_w'] = TB.twin_mixed(A, Q, P0, R0, *(PB if sym else CR))
            except Exception as ex: o['err'] = repr(ex)[:120]
            o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
