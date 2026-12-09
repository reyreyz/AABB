"""Sparse-transfer twin: P_k, R_k from k = 2 flow steps (symmetric line-block GS on A_Q), entries < 0.05 column max
dropped on non-core rows with row-sum rescaling (keeps Phi P = I and P 1 = P* 1 row sums); smoother = final fixed rules
(RS/RSd: pblk; AIR: QQC; SA/UA/PW: sym -> pblk, nonsym -> C).  Records rho, nnz/col of P_k and of E's P.
usage: python twogrid_sparse_run.py out.jsonl m [families] [k] [drop]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP
out, m = sys.argv[1], int(sys.argv[2]); fams = sys.argv[3].split('|') if len(sys.argv) > 3 and sys.argv[3] else None
K = int(sys.argv[4]) if len(sys.argv) > 4 else 2; DROP = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
PB = ([('p', 'f')] * 2, [('p', 'f')] * 2); CR = ([('p', 'f'), ('q', 'b')], [('q', 'b'), ('p', 'f')])
done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
for fam, P in PP.FAMILIES.items():
    if fams and fam not in fams: continue
    if not fams and fam[:2] in ('F8', 'F9'): continue
    for name, g, kw in P:
        A = sp.csr_matrix(g(m, **kw)); sym = bool(abs(A - A.T).max() <= 1e-12 * abs(A).max())
        for meth in TG.METHODS:
            if (fam, name, meth) in done: continue
            t0 = time.time(); o = dict(fam=fam, prob=name, m=m, method=meth, sym=sym, k=K, drop=DROP)
            try:
                ml = TG.ml_E(A, meth); kind = 'cf' if meth in ('RS', 'RSd', 'AIR') else 'r0'
                Q, P0, R0, qa = TG.complement(A, meth, ml, kind); PE = ml.levels[0].P; o['nnzE'] = PE.nnz / PE.shape[1]
                Pk, Rk, o['nnzP'] = TB.flow_PR_pdrop(A, Q, P0, R0, K, drop=DROP, rowsum=True)
                if meth == 'AIR':
                    C = np.flatnonzero(ml.levels[0].splitting)
                    o['rho_sp'] = TB.twin_mixed(A, Q, P0, R0, [], [('q', 'f'), ('q', 'f'), ('c', 'f')], Conly=C, PR=(Pk, Rk))
                else:
                    rule = PB if (meth in ('RS', 'RSd') or sym) else CR
                    o['rho_sp'] = TB.twin_mixed(A, Q, P0, R0, *rule, PR=(Pk, Rk))
            except Exception as ex: o['err'] = repr(ex)[:120]
            o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
