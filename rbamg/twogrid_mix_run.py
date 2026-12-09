"""Mixed-sweep twins (q = line-block GS on A_Q, p = projected line-block GS on A), several fixed rules.
aggregation (SA, UA, PW; r0):  PQ = pf qf | qf pf,  A = pf qb | qf pb,  C = pf qb | qb pf
AIR (cf):                      post only: QP = qf pf (F-lines for q, all of A for p),  QQ = qf qf (= qblk)
also stores 'sym' (A symmetric?) so a rule can be fixed per (method, symmetry) a priori.
usage: python twogrid_mix_run.py out.jsonl m [families]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP
RULES = {'PQ': ([('p', 'f'), ('q', 'f')], [('q', 'f'), ('p', 'f')]),
         'A':  ([('p', 'f'), ('q', 'b')], [('q', 'f'), ('p', 'b')]),
         'C':  ([('p', 'f'), ('q', 'b')], [('q', 'b'), ('p', 'f')])}
AIRR = {'QP': ([], [('q', 'f'), ('p', 'f')]), 'QPb': ([], [('q', 'f'), ('p', 'b')])}
out, m = sys.argv[1], int(sys.argv[2]); fams = sys.argv[3].split('|') if len(sys.argv) > 3 else None
done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
for fam, P in PP.FAMILIES.items():
    if fams and fam not in fams: continue
    if not fams and fam[:2] in ('F8', 'F9'): continue
    for name, g, kw in P:
        A = sp.csr_matrix(g(m, **kw)); sym = bool(abs(A - A.T).max() <= 1e-12 * abs(A).max())
        for meth in ('AIR', 'SA', 'UA', 'PW'):
            if (fam, name, meth) in done: continue
            t0 = time.time(); o = dict(fam=fam, prob=name, m=m, method=meth, sym=sym)
            try:
                ml = TG.ml_E(A, meth); kind = 'cf' if meth == 'AIR' else 'r0'; Q, P0, R0, qa = TG.complement(A, meth, ml, kind)
                for k, (pre, post) in (AIRR if meth == 'AIR' else RULES).items():
                    o['rho_' + k] = TB.twin_mixed(A, Q, P0, R0, pre, post)
            except Exception as ex: o['err'] = repr(ex)[:120]
            o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
