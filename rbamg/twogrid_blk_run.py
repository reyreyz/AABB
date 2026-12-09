"""Two-grid sweep with strength LINE-block GS smoothers (theta = 0.5, <= 2 strongest neighbours per point, cap 128), sweeps ff|ff (AIR: -|ff on F only).
rhoE      : E as shipped
rhoE_blk  : E's hierarchy with block GS on A (strength blocks of A) -- matched-smoother baseline
rho_twblk : E' = limit transfers + block GS on A_Q (strength blocks of A_Q); complement cf (RS, RSd, AIR) / r0 (SA, UA, PW)
usage: python twogrid_blk_run.py out.jsonl m [families]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP
out, m = sys.argv[1], int(sys.argv[2]); fams = sys.argv[3].split('|') if len(sys.argv) > 3 else None
done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
for fam, P in PP.FAMILIES.items():
    if fams and fam not in fams: continue
    if not fams and fam[:2] in ('F8', 'F9'): continue
    for name, g, kw in P:
        A = sp.csr_matrix(g(m, **kw))
        for meth in TG.METHODS:
            if (fam, name, meth) in done: continue
            t0 = time.time(); o = dict(fam=fam, prob=name, m=m, n=A.shape[0], method=meth)
            try:
                ml = TG.ml_E(A, meth); o['rhoE'] = TG.rho_E(A, ml)
                kind = 'cf' if meth in ('RS', 'RSd', 'AIR') else 'r0'; Q, P0, R0, qa = TG.complement(A, meth, ml, kind)
                sw = ((), ('f', 'f')) if meth == 'AIR' else (('f', 'f'), ('f', 'f'))
                Fo = np.flatnonzero(ml.levels[0].splitting == 0) if meth == 'AIR' else None
                o['rho_twblk'], o['bs'] = TB.twin_blk(A, Q, P0, R0, sw)
                o['rhoE_blk'] = TB.E_blk(A, ml, sw, Fonly=Fo)
            except Exception as ex: o['err'] = repr(ex)[:120]
            o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n')
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}), flush=True)
