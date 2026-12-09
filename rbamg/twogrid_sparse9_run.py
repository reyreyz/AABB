"""Sparse twin v9 for AIR: P flowed from P_E (k=1, drop 0.05, row-sum) as v2, and R flowed from R_E too
(kR=1, dropR=0.01, NO row-sum) with each row of R also keeping its nnz(R_E row) largest entries (union), instead of R = R_E. Post-smoother q f, q f, C f as v2. Records nnz/row of R and R_E.
usage: python twogrid_sparse9_run.py out.jsonl m part nparts [families]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP
out, m, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
fams = sys.argv[5].split('|') if len(sys.argv) > 5 and sys.argv[5] else None
done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
jobs = [(fam, name, g, kw) for fam, P in PP.FAMILIES.items() if (fam in fams if fams else fam[:2] not in ('F8', 'F9')) for name, g, kw in P]
for fam, name, g, kw in jobs[part::nparts]:
    meth = 'AIR'
    if (fam, name, meth) in done: continue
    A = sp.csr_matrix(g(m, **kw)); t0 = time.time(); o = dict(fam=fam, prob=name, m=m, method=meth)
    try:
        ml = TG.ml_E(A, meth); Q, P0, R0, qa = TG.complement(A, meth, ml, 'cf'); PE = sp.csr_matrix(ml.levels[0].P); RE = sp.csr_matrix(ml.levels[0].R)
        C = np.flatnonzero(ml.levels[0].splitting)
        Pk, Rk, o['nnzP'] = TB.flow_PR_pdrop(A, Q, PE, RE, 1, drop=0.05, rowsum=True, kR=1, dropR=0.01, rowsumR=False, Rbudget='R0')
        o['nnzR'] = float((np.abs(Rk) > 1e-14).sum() / Rk.shape[0]); o['nnzRE'] = RE.nnz / RE.shape[0]
        o['rho_sp'] = TB.twin_mixed(A, Q, PE, RE, [], [('q', 'f'), ('q', 'f'), ('C', 'f')], Conly=C, PR=(Pk, Rk))
    except Exception as ex: o['err'] = repr(ex)[:120]
    o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
