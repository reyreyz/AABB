"""Work per two-grid cycle for AIR with the recommended sparse rule v9 (flowed P and flowed R, Rbudget='R0'), replacing the v2 count
(R = R_E) of twogrid_work_rec_run.py for AIR.  Same work model: sweeps (2 n_F + n_C)/n + 1 + (nnz P + nnz R + nnz A_sigma)/nnz A.
usage: python twogrid_work_air9_run.py out.jsonl m [families]"""
import sys, os, json, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP
out, m = sys.argv[1], int(sys.argv[2]); fams = sys.argv[3].split('|') if len(sys.argv) > 3 and sys.argv[3] else None
done = {(d['fam'], d['prob']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
nz = lambda X, tol=1e-14: int((np.abs(X) > tol).sum()) if isinstance(X, np.ndarray) else X.nnz
for fam, P in PP.FAMILIES.items():
    if not (fam in fams if fams else fam[:2] not in ('F8', 'F9')): continue
    for name, g, kw in P:
        if (fam, name) in done: continue
        A = sp.csr_matrix(g(m, **kw)); nA = A.nnz; o = dict(fam=fam, prob=name, m=m, method='AIR')
        try:
            ml = TG.ml_E(A, 'AIR'); PE = sp.csr_matrix(ml.levels[0].P); RE = sp.csr_matrix(ml.levels[0].R); AcE = ml.levels[1].A
            Q, P0, R0, qa = TG.complement(A, 'AIR', ml, 'cf'); nC = len(np.flatnonzero(ml.levels[0].splitting)); sm = (2 * (A.shape[0] - nC) + nC) / A.shape[0]
            Pk, Rk, _ = TB.flow_PR_pdrop(A, Q, PE, RE, 1, drop=0.05, rowsum=True, kR=1, dropR=0.01, rowsumR=False, Rbudget='R0')
            Ac = Rk @ (A @ Pk); Ac[np.abs(Ac) < 1e-12 * np.abs(Ac).max()] = 0
            o['WE'] = sm + 1 + (PE.nnz + RE.nnz + AcE.nnz) / nA; o['WT'] = sm + 1 + (nz(Pk) + nz(Rk) + nz(Ac)) / nA
            o['ocE'] = 1 + AcE.nnz / nA; o['ocT'] = 1 + nz(Ac) / nA
        except Exception as ex: o['err'] = repr(ex)[:120]
        open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
