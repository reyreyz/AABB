"""Sparse twins v3: one fixed rule change vs v2, for the C/F methods and PW only (SA/UA keep v2).
 RS, RSd, PW, AIR: k = 2 flow steps, drop 0.02 (+ row-sum); otherwise identical to twogrid_sparse2_run.py.
usage: python twogrid_sparse3_run.py out.jsonl m part nparts [families]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP
out, m, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
fams = sys.argv[5].split('|') if len(sys.argv) > 5 and sys.argv[5] else None
SY = ([('a', 'f'), ('q', 'f')], [('q', 'b'), ('a', 'b')]); AL = ([('a', 'f'), ('q', 'b')], [('q', 'f'), ('a', 'b')])
done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
jobs = [(fam, name, g, kw) for fam, P in PP.FAMILIES.items() if (fam in fams if fams else fam[:2] not in ('F8', 'F9')) for name, g, kw in P]
for fam, name, g, kw in jobs[part::nparts]:
    A = sp.csr_matrix(g(m, **kw)); sym = bool(abs(A - A.T).max() <= 1e-12 * abs(A).max())
    for meth in ('RS', 'RSd', 'AIR', 'PW'):
        if (fam, name, meth) in done: continue
        t0 = time.time(); o = dict(fam=fam, prob=name, m=m, method=meth, sym=sym)
        try:
            ml = TG.ml_E(A, meth); kind = 'cf' if meth in ('RS', 'RSd', 'AIR') else 'r0'
            Q, P0, R0, qa = TG.complement(A, meth, ml, kind); PE = sp.csr_matrix(ml.levels[0].P); RE = sp.csr_matrix(ml.levels[0].R)
            if meth == 'AIR':
                Pk, _, o['nnzP'] = TB.flow_PR_pdrop(A, Q, PE, RE, 2, drop=0.02, rowsum=True, kR=0); C = np.flatnonzero(ml.levels[0].splitting)
                o['rho_sp'] = TB.twin_mixed(A, Q, PE, RE, [], [('q', 'f'), ('q', 'f'), ('C', 'f')], Conly=C, PR=(Pk, RE.toarray()))
            else:
                S0, T0 = (PE, RE) if meth in ('RS', 'RSd') else (P0, R0)
                Pk, Rk, o['nnzP'] = TB.flow_PR_pdrop(A, Q, S0, T0, 2, drop=0.02, rowsum=True, dropR=0.01, rowsumR=False)
                if sym: Rk = Pk.T
                o['rho_sp'] = TB.twin_mixed(A, Q, S0, T0, *(SY if sym else AL), PR=(Pk, Rk))
        except Exception as ex: o['err'] = repr(ex)[:120]
        o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
