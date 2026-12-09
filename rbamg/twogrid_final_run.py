"""One-shot runner of the FINAL fixed rules (exact limit transfers) + baselines, for new sizes.
 rhoE (as shipped), rhoE_ff (point GS ff), rhoE_blk (line-block GS, F-lines for AIR), rhoE_blkfull (AIR: full-A lines), rho_tw (final rule).
usage: python twogrid_final_run.py out.jsonl m [families]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, twogrid_ff as TF, emap_problems as PP, twogrid_wcomp as WC
out, m = sys.argv[1], int(sys.argv[2]); fams = sys.argv[3].split('|') if len(sys.argv) > 3 and sys.argv[3] else None
PB = ([('p', 'f')] * 2, [('p', 'f')] * 2); QB = ([('q', 'f')] * 2, [('q', 'f')] * 2); CR = ([('p', 'f'), ('q', 'b')], [('q', 'b'), ('p', 'f')])
done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
for fam, P in PP.FAMILIES.items():
    if fams and fam not in fams: continue
    if not fams and fam[:2] in ('F8', 'F9'): continue
    for name, g, kw in P:
        A = sp.csr_matrix(g(m, **kw)); sym = bool(abs(A - A.T).max() <= 1e-12 * abs(A).max())
        for meth in TG.METHODS:
            if (fam, name, meth) in done: continue
            t0 = time.time(); o = dict(fam=fam, prob=name, m=m, n=A.shape[0], method=meth, sym=sym)
            try:
                ml = TG.ml_E(A, meth); o['rhoE'] = TG.rho_E(A, ml)
                if meth in ('RS', 'RSd', 'AIR'):
                    Q, P0, R0, qa = TG.complement(A, meth, ml, 'cf')
                    if meth == 'AIR':
                        C = np.flatnonzero(ml.levels[0].splitting); Fo = np.flatnonzero(ml.levels[0].splitting == 0)
                        o['rho_tw'] = TB.twin_mixed(A, Q, P0, R0, [], [('q', 'f'), ('q', 'f'), ('c', 'f')], Conly=C)
                        sw = ((), ('f', 'f'))
                    else:
                        o['rho_tw'] = TB.twin_mixed(A, Q, P0, R0, *(PB if sym else QB)); sw = (('f', 'f'), ('f', 'f')); Fo = None
                else:
                    if sym:
                        if meth == 'PW': Agg = sp.csr_matrix(ml.levels[0].P); Agg.data[:] = 1
                        else: Agg = sp.csr_matrix(ml.levels[0].AggOp)
                        Q, P0, R0, qa = WC.complement_w(A, Agg, np.sqrt(np.abs(A.diagonal()))); o['rho_tw'] = TB.twin_mixed(A, Q, P0, R0, *PB)
                    else:
                        Q, P0, R0, qa = TG.complement(A, meth, ml, 'r0'); o['rho_tw'] = TB.twin_mixed(A, Q, P0, R0, *CR)
                    sw = (('f', 'f'), ('f', 'f')); Fo = None
                ml = TG.ml_E(A, meth); o['rhoE_blk'] = TB.E_blk(A, ml, sw, Fonly=Fo)
                if meth == 'AIR': ml = TG.ml_E(A, meth); o['rhoE_blkfull'] = TB.E_blk(A, ml, sw)
                ml = TG.ml_E(A, meth); o['rhoE_ff'] = TF.E_ff(A, meth, ml)
            except Exception as ex: o['err'] = repr(ex)[:120]
            o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}), flush=True)
