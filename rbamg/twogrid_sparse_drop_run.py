"""Re-run the weak sparse cases (hard pairs with sparse rho >= 0.15) with drop in {0.02, 0.01}, k = 2 (C/F k = 2 from P_E).
usage: python twogrid_sparse_drop_run.py out.jsonl part nparts"""
import sys, os, json, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP
out, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
SY = ([('a', 'f'), ('q', 'f')], [('q', 'b'), ('a', 'b')]); AL = ([('a', 'f'), ('q', 'b')], [('q', 'f'), ('a', 'b')])
S = {}
for f in ('results_twogrid_sparse2_m64a.jsonl', 'results_twogrid_sparse2_m64b.jsonl', 'results_twogrid_sparse2_m64c.jsonl', 'results_twogrid_sparse2_m16_3d.jsonl'):
    for r in map(json.loads, open(f)):
        if 'err' not in r and r['rho_sp'] >= 0.15: S[(r['fam'], r['prob'], r['method'], r['m'])] = r
todo = sorted(S)[part::nparts]
done = {(d['fam'], d['prob'], d['method'], d['m'], d['drop']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
for fam, name, meth, m in todo:
    g, kw = [(g, kw) for n, g, kw in PP.FAMILIES[fam] if n == name][0]; A = sp.csr_matrix(g(m, **kw)); sym = bool(abs(A - A.T).max() <= 1e-12 * abs(A).max())
    ml = TG.ml_E(A, meth); kind = 'cf' if meth in ('RS', 'RSd', 'AIR') else 'r0'
    Q, P0, R0, qa = TG.complement(A, meth, ml, kind); PE = sp.csr_matrix(ml.levels[0].P); RE = sp.csr_matrix(ml.levels[0].R)
    for drop in (0.02, 0.01):
        if (fam, name, meth, m, drop) in done: continue
        o = dict(fam=fam, prob=name, method=meth, m=m, drop=drop, rho_sp05=S[(fam, name, meth, m)]['rho_sp'], nnz05=S[(fam, name, meth, m)]['nnzP'])
        try:
            if meth == 'AIR':
                Pk, _, o['nnzP'] = TB.flow_PR_pdrop(A, Q, PE, RE, 2, drop=drop, rowsum=True, kR=0); C = np.flatnonzero(ml.levels[0].splitting)
                o['rho'] = TB.twin_mixed(A, Q, PE, RE, [], [('q', 'f'), ('q', 'f'), ('C', 'f')], Conly=C, PR=(Pk, RE.toarray()))
            else:
                S0, T0 = (PE, RE) if meth in ('RS', 'RSd') else (P0, R0)
                Pk, Rk, o['nnzP'] = TB.flow_PR_pdrop(A, Q, S0, T0, 2, drop=drop, rowsum=True, dropR=0.01, rowsumR=False)
                if sym: Rk = Pk.T
                o['rho'] = TB.twin_mixed(A, Q, S0, T0, *(SY if sym else AL), PR=(Pk, Rk))
        except Exception as ex: o['err'] = repr(ex)[:120]
        open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
