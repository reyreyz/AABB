"""Sparse twins v2 (stable with inexact transfers: no projected sweeps except where noted).
 RS, RSd : P_1 from E's P_E (1 flow step, drop 0.05 + row-sum), R = P_1^T if A symmetric else R_1 (drop 0.01, no row-sum)
 AIR     : P_1 from P_E (drop 0.05 + row-sum), R = R_E (AIR's own restriction), post = q f, q f, C f (unprojected C sweep)
 SA/UA/PW: P_2 from T (2 steps, drop 0.05 + row-sum), R = P_2^T if symmetric else R_2 (drop 0.01, no row-sum)
 smoother (non-AIR): symmetric A -> pre (a f, q f) post (q b, a b);  nonsymmetric -> pre (a f, q b) post (q f, a b)
   a = unprojected line-block GS on A, q = line-block GS on A_Q (Q-space).
usage: python twogrid_sparse2_run.py out.jsonl m [families]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP
out, m = sys.argv[1], int(sys.argv[2]); fams = sys.argv[3].split('|') if len(sys.argv) > 3 and sys.argv[3] else None
SY = ([('a', 'f'), ('q', 'f')], [('q', 'b'), ('a', 'b')]); AL = ([('a', 'f'), ('q', 'b')], [('q', 'f'), ('a', 'b')])
done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
for fam, P in PP.FAMILIES.items():
    if fams and fam not in fams: continue
    if not fams and fam[:2] in ('F8', 'F9'): continue
    for name, g, kw in P:
        A = sp.csr_matrix(g(m, **kw)); sym = bool(abs(A - A.T).max() <= 1e-12 * abs(A).max())
        for meth in TG.METHODS:
            if (fam, name, meth) in done: continue
            t0 = time.time(); o = dict(fam=fam, prob=name, m=m, method=meth, sym=sym)
            try:
                ml = TG.ml_E(A, meth); kind = 'cf' if meth in ('RS', 'RSd', 'AIR') else 'r0'
                Q, P0, R0, qa = TG.complement(A, meth, ml, kind); PE = sp.csr_matrix(ml.levels[0].P); RE = sp.csr_matrix(ml.levels[0].R)
                o['nnzE'] = PE.nnz / PE.shape[1]
                if meth == 'AIR':
                    Pk, _, o['nnzP'] = TB.flow_PR_pdrop(A, Q, PE, RE, 1, drop=0.05, rowsum=True, kR=0)
                    C = np.flatnonzero(ml.levels[0].splitting)
                    o['rho_sp'] = TB.twin_mixed(A, Q, PE, RE, [], [('q', 'f'), ('q', 'f'), ('C', 'f')], Conly=C, PR=(Pk, RE.toarray()))
                else:
                    S0, T0, k = (PE, RE, 1) if meth in ('RS', 'RSd') else (P0, R0, 2)
                    Pk, Rk, o['nnzP'] = TB.flow_PR_pdrop(A, Q, S0, T0, k, drop=0.05, rowsum=True, dropR=0.01, rowsumR=False)
                    if sym: Rk = Pk.T
                    o['rho_sp'] = TB.twin_mixed(A, Q, S0, T0, *(SY if sym else AL), PR=(Pk, Rk))
            except Exception as ex: o['err'] = repr(ex)[:120]
            o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
