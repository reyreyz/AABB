"""Sparse twin v8: v5 transfers (SA/UA/PW, k = 4, Phi1 rescale) evaluated with two smoother rules: aq (v5) and aa = pure line-block GS on A (pre a f, a f; post a b, a b; nonsymmetric: a f, a b | a f, a b), drop 0.05, R = P^T if symmetric) except the row-sum fix preserves
P (Phi 1) (the coarse representation of the near-kernel constant; Phi 1 = sqrt|agg| for SA's normalised tentative) instead of P 1_c.
For RS/RSd/AIR/UA/PW, Phi 1 = 1_c so v4 = v2 there (checked: field c1dev).
usage: python twogrid_sparse4_run.py out.jsonl m part nparts [families]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP
out, m, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
fams = sys.argv[5].split('|') if len(sys.argv) > 5 and sys.argv[5] else None
SY = ([('a', 'f'), ('q', 'f')], [('q', 'b'), ('a', 'b')]); AL = ([('a', 'f'), ('q', 'b')], [('q', 'f'), ('a', 'b')])
SYa = ([('a', 'f'), ('a', 'f')], [('a', 'b'), ('a', 'b')]); ALa = ([('a', 'f'), ('a', 'b')], [('a', 'f'), ('a', 'b')])
done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
jobs = [(fam, name, g, kw) for fam, P in PP.FAMILIES.items() if (fam in fams if fams else fam[:2] not in ('F8', 'F9')) for name, g, kw in P]
for fam, name, g, kw in jobs[part::nparts]:
    A = sp.csr_matrix(g(m, **kw)); sym = bool(abs(A - A.T).max() <= 1e-12 * abs(A).max())
    for meth in ('SA', 'UA', 'PW'):
        if (fam, name, meth) in done: continue
        t0 = time.time(); o = dict(fam=fam, prob=name, m=m, method=meth, sym=sym)
        try:
            ml = TG.ml_E(A, meth); Q, P0, R0, qa = TG.complement(A, meth, ml, 'r0'); Phi = TG.phi_of(Q, P0)
            c1 = np.asarray(Phi @ np.ones(A.shape[0])).reshape(-1, 1); o['c1dev'] = float(np.abs(c1 - 1).max())
            if True:
                Pk, Rk, o['nnzP'] = TB.flow_PR_pdrop(A, Q, P0, R0, 4, drop=0.05, rowsum=True, dropR=0.01, rowsumR=False, Bc=c1, bc_mult=True)
                if sym: Rk = Pk.T
                o['rho_aq'] = TB.twin_mixed(A, Q, P0, R0, *(SY if sym else AL), PR=(Pk, Rk))
                o['rho_aa'] = TB.twin_mixed(A, Q, P0, R0, *(SYa if sym else ALa), PR=(Pk, Rk))
        except Exception as ex: o['err'] = repr(ex)[:120]
        o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
