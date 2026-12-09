"""Mesh dependence of the recommended sparse twin rule (RS v3, AIR v9, SA/PW v5) on the non-trivial cases, m = 32, 48, 64.
usage: python twogrid_meshdep_rec.py out.jsonl m"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP
out, MS = sys.argv[1], [int(x) for x in sys.argv[2].split(',')]; METHS = sys.argv[3].split(',') if len(sys.argv) > 3 else ('RS', 'AIR', 'SA', 'PW')
CASES = [('F5 heatflux', 'eps1e-06'), ('F1 aniso', 'eps1e-02 th0.39'), ('F1 aniso', 'eps1e-04 th0.79'), ('F2 jump', 'checker c1e+06'),
         ('F3 convdiff', 'recirc eps1e-04'), ('F7 graph', 'rgg')]
SY = ([('a', 'f'), ('q', 'f')], [('q', 'b'), ('a', 'b')]); AL = ([('a', 'f'), ('q', 'b')], [('q', 'f'), ('a', 'b')])
done = {(d['prob'], d['m'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
for m in MS:
    for fam, name in CASES:
        g, kw = [(g, kw) for n, g, kw in PP.FAMILIES[fam] if n == name][0]; A = sp.csr_matrix(g(m, **kw))
        sym = bool(abs(A - A.T).max() <= 1e-12 * abs(A).max())
        for meth in METHS:
            if (name, m, meth) in done: continue
            t0 = time.time(); o = dict(fam=fam, prob=name, m=m, method=meth)
            try:
                ml = TG.ml_E(A, meth); o['rhoE'] = TG.rho_E(A, ml); kind = 'cf' if meth in ('RS', 'AIR') else 'r0'
                Q, P0, R0, qa = TG.complement(A, meth, ml, kind); PE = sp.csr_matrix(ml.levels[0].P); RE = sp.csr_matrix(ml.levels[0].R)
                o['nnzE'] = PE.nnz / PE.shape[1]
                if meth == 'AIR':
                    Pk, Rk, o['nnzP'] = TB.flow_PR_pdrop(A, Q, PE, RE, 1, drop=0.05, rowsum=True, kR=1, dropR=0.01, rowsumR=False, Rbudget='R0'); C = np.flatnonzero(ml.levels[0].splitting)
                    o['rho_sp'] = TB.twin_mixed(A, Q, PE, RE, [], [('q', 'f'), ('q', 'f'), ('C', 'f')], Conly=C, PR=(Pk, Rk))
                else:
                    if meth == 'RS':
                        S0, T0 = PE, RE; Pk, Rk, o['nnzP'] = TB.flow_PR_pdrop(A, Q, PE, RE, 2, drop=0.02, rowsum=True, dropR=0.01, rowsumR=False)
                    else:
                        S0, T0 = P0, R0; c1 = np.asarray(TG.phi_of(Q, P0) @ np.ones(A.shape[0])).reshape(-1, 1)
                        Pk, Rk, o['nnzP'] = TB.flow_PR_pdrop(A, Q, P0, R0, 4, drop=0.05, rowsum=True, dropR=0.01, rowsumR=False, Bc=c1, bc_mult=True)
                    if sym: Rk = Pk.T
                    o['rho_sp'] = TB.twin_mixed(A, Q, S0, T0, *(SY if sym else AL), PR=(Pk, Rk))
            except Exception as ex: o['err'] = repr(ex)[:120]
            o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
