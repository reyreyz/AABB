"""Mock-cycle-driven sparsity budget (adaptive setup, no per-problem tuning).
target  = max(2 rho_CR, 0.05), rho_CR = rate of complement relaxation on A_Q (TB.cr_rate; mock cycle, cf. Brandt's HCR)
start from the fixed rule's drop d0 (RS/RSd 0.02, SA/UA/PW 0.05, AIR 0.05 on P), then d0/2, d0/4, d0/8, d0/16 until
rho_sparse <= target or nnz/col(P) > 3 x nnz/col at d0. Records every attempt.
usage: python twogrid_mockbudget_run.py out.jsonl m part nparts [families]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP
out, m, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
fams = sys.argv[5].split('|') if len(sys.argv) > 5 and sys.argv[5] else None
SY = ([('a', 'f'), ('q', 'f')], [('q', 'b'), ('a', 'b')]); AL = ([('a', 'f'), ('q', 'b')], [('q', 'f'), ('a', 'b')])
done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
jobs = [(fam, name, g, kw) for fam, P in PP.FAMILIES.items() if (fam in fams if fams else fam[:2] not in ('F8', 'F9')) for name, g, kw in P]
for fam, name, g, kw in jobs[part::nparts]:
    A = sp.csr_matrix(g(m, **kw)); sym = bool(abs(A - A.T).max() <= 1e-12 * abs(A).max())
    for meth in TG.METHODS:
        if (fam, name, meth) in done: continue
        t0 = time.time(); o = dict(fam=fam, prob=name, m=m, method=meth, tries=[])
        try:
            ml = TG.ml_E(A, meth); kind = 'cf' if meth in ('RS', 'RSd', 'AIR') else 'r0'
            Q, P0, R0, qa = TG.complement(A, meth, ml, kind); PE = sp.csr_matrix(ml.levels[0].P); RE = sp.csr_matrix(ml.levels[0].R)
            o['rho_cr'] = TB.cr_rate(A, Q); target = max(2 * o['rho_cr'], 0.05); o['target'] = target
            if meth == 'AIR':
                C = np.flatnonzero(ml.levels[0].splitting)
                def build(d):
                    Pk, Rk, nz = TB.flow_PR_pdrop(A, Q, PE, RE, 1, drop=d, rowsum=True, kR=1, dropR=0.01, rowsumR=False, Rbudget='R0')
                    return nz, TB.twin_mixed(A, Q, PE, RE, [], [('q', 'f'), ('q', 'f'), ('C', 'f')], Conly=C, PR=(Pk, Rk))
                d0 = 0.05
            elif meth in ('RS', 'RSd'):
                def build(d):
                    Pk, Rk, nz = TB.flow_PR_pdrop(A, Q, PE, RE, 2, drop=d, rowsum=True, dropR=0.01, rowsumR=False)
                    if sym: Rk = Pk.T
                    return nz, TB.twin_mixed(A, Q, PE, RE, *(SY if sym else AL), PR=(Pk, Rk))
                d0 = 0.02
            else:
                c1 = np.asarray(TG.phi_of(Q, P0) @ np.ones(A.shape[0])).reshape(-1, 1)
                def build(d):
                    Pk, Rk, nz = TB.flow_PR_pdrop(A, Q, P0, R0, 4, drop=d, rowsum=True, dropR=0.01, rowsumR=False, Bc=c1, bc_mult=True)
                    if sym: Rk = Pk.T
                    return nz, TB.twin_mixed(A, Q, P0, R0, *(SY if sym else AL), PR=(Pk, Rk))
                d0 = 0.05
            nz0 = None
            for d in (d0, d0 / 2, d0 / 4, d0 / 8, d0 / 16):
                nz, r = build(d); nz0 = nz if nz0 is None else nz0
                if nz > 3 * nz0: break                                   # budget cap: over-cap attempt discarded
                o['tries'].append([d, nz, r]); o['drop'], o['nnzP'], o['rho_sp'] = d, nz, r
                if r <= target: break
        except Exception as ex: o['err'] = repr(ex)[:120]
        o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
