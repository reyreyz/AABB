"""Work per two-grid cycle for the size study of twogrid_tg_scaling.py (same five pairs, same transfers), in the work model of
twogrid_work_rec_run.py / twogrid_work_air9_run.py:  W = sweeps + 1 (residual) + (nnz P + nnz R + nnz A_sigma) / nnz A,
sweeps = 4 (pyamg: symmetric GS before and after; flowed: two sweeps before, two after), AIR: (2 n_F + n_C) / n (F-F-C post only).
usage: python twogrid_tg_work_run.py out.jsonl m[,m...]"""
import sys, os, json, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP
out, MS = sys.argv[1], [int(x) for x in sys.argv[2].split(',')]
CASES = [('F3 convdiff', 'recirc eps1e-04', 'RS'), ('F5 heatflux', 'eps1e-06', 'RS'), ('F1 aniso', 'eps1e-02 th0.39', 'AIR'),
         ('F2 jump', 'checker c1e+06', 'SA'), ('F1 aniso', 'eps1e-02 th0.39', 'PW')]
nz = lambda X, tol=1e-14: int((np.abs(X) > tol).sum()) if isinstance(X, np.ndarray) else X.nnz
done = {(d['prob'], d['m'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
for m in MS:
    for fam, name, meth in CASES:
        if (name, m, meth) in done: continue
        g, kw = [(g, kw) for n, g, kw in PP.FAMILIES[fam] if n == name][0]; A = sp.csr_matrix(g(m, **kw)); nA = A.nnz
        sym = bool(abs(A - A.T).max() <= 1e-12 * abs(A).max()); o = dict(fam=fam, prob=name, m=m, method=meth)
        ml = TG.ml_E(A, meth); PE = sp.csr_matrix(ml.levels[0].P); RE = sp.csr_matrix(ml.levels[0].R); AcE = ml.levels[1].A
        Q, P0, R0, qa = TG.complement(A, meth, ml, 'cf' if meth in ('RS', 'AIR') else 'r0')
        if meth == 'AIR':
            nC = len(np.flatnonzero(ml.levels[0].splitting)); sm = (2 * (A.shape[0] - nC) + nC) / A.shape[0]
            Pk, Rk, _ = TB.flow_PR_pdrop(A, Q, PE, RE, 1, drop=0.05, rowsum=True, kR=1, dropR=0.01, rowsumR=False, Rbudget='R0')
        else:
            sm = 4.0
            if meth == 'RS': Pk, Rk, _ = TB.flow_PR_pdrop(A, Q, PE, RE, 2, drop=0.02, rowsum=True, dropR=0.01, rowsumR=False)
            else:
                c1 = np.asarray(TG.phi_of(Q, P0) @ np.ones(A.shape[0])).reshape(-1, 1)
                Pk, Rk, _ = TB.flow_PR_pdrop(A, Q, P0, R0, 4, drop=0.05, rowsum=True, dropR=0.01, rowsumR=False, Bc=c1, bc_mult=True)
            if sym: Rk = Pk.T
        Pk = sp.csr_matrix(Pk); Rk = sp.csr_matrix(Rk); Ac = sp.csr_matrix(Rk @ (A @ Pk)); Ac.data[np.abs(Ac.data) < 1e-12 * np.abs(Ac.data).max()] = 0; Ac.eliminate_zeros()
        o['WE'] = sm + 1 + (PE.nnz + RE.nnz + AcE.nnz) / nA; o['WT'] = sm + 1 + (nz(Pk) + nz(Rk) + Ac.nnz) / nA
        open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
