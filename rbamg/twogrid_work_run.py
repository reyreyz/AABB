"""Work per two-grid cycle (units of nnz(A)) for E and for the sparse twin v2, and work-normalised rates rho^(1/W).
W = smoothing sweeps (each = 1, AIR: (2 n_F + n_C)/n) + 1 (residual) + (nnz P + nnz R)/nnz A + nnz(Ac)/nnz A.
usage: python twogrid_work_run.py out.jsonl m [families]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP
out, m = sys.argv[1], int(sys.argv[2]); fams = sys.argv[3].split('|') if len(sys.argv) > 3 and sys.argv[3] else None
done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
nz = lambda X, tol=1e-14: int((np.abs(X) > tol).sum()) if isinstance(X, np.ndarray) else X.nnz
for fam, P in PP.FAMILIES.items():
    if fams and fam not in fams: continue
    if not fams and fam[:2] in ('F8', 'F9'): continue
    for name, g, kw in P:
        A = sp.csr_matrix(g(m, **kw)); sym = bool(abs(A - A.T).max() <= 1e-12 * abs(A).max()); nA = A.nnz
        for meth in TG.METHODS:
            if (fam, name, meth) in done: continue
            o = dict(fam=fam, prob=name, m=m, method=meth)
            try:
                ml = TG.ml_E(A, meth); PE = sp.csr_matrix(ml.levels[0].P); RE = sp.csr_matrix(ml.levels[0].R); AcE = ml.levels[1].A
                kind = 'cf' if meth in ('RS', 'RSd', 'AIR') else 'r0'; Q, P0, R0, qa = TG.complement(A, meth, ml, kind)
                if meth == 'AIR':
                    sm = (2 * (A.shape[0] - len(np.flatnonzero(ml.levels[0].splitting))) + len(np.flatnonzero(ml.levels[0].splitting))) / A.shape[0]
                    Pk, _, _ = TB.flow_PR_pdrop(A, Q, PE, RE, 1, drop=0.05, rowsum=True, kR=0); Rk = RE.toarray()
                    smE = smT = sm
                else:
                    S0, T0, k = (PE, RE, 1) if meth in ('RS', 'RSd') else (P0, R0, 2)
                    Pk, Rk, _ = TB.flow_PR_pdrop(A, Q, S0, T0, k, drop=0.05, rowsum=True, dropR=0.01, rowsumR=False)
                    if sym: Rk = Pk.T
                    smE = 4.0 if meth != 'PW' else 4.0; smT = 4.0
                Ac = Rk @ (A @ Pk); Ac[np.abs(Ac) < 1e-12 * np.abs(Ac).max()] = 0
                o['WE'] = smE + 1 + (PE.nnz + RE.nnz + AcE.nnz) / nA
                o['WT'] = smT + 1 + (nz(Pk) + nz(Rk) + nz(Ac)) / nA
                o['ocE'] = 1 + AcE.nnz / nA; o['ocT'] = 1 + nz(Ac) / nA
            except Exception as ex: o['err'] = repr(ex)[:120]
            open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
