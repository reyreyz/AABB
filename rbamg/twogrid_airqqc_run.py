"""AIR twin matched to AIR's own F-F-C post-smoothing at equal cost (2 n_F + n_C):
post = line-block GS on A_FF (forward), again, then a projected C-point line-GS sweep  e <- e - (y - P* Phi y), y on C.
usage: python twogrid_airqqc_run.py out.jsonl m [families]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP
out, m = sys.argv[1], int(sys.argv[2]); fams = sys.argv[3].split('|') if len(sys.argv) > 3 else None
done = {(d['fam'], d['prob']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
for fam, P in PP.FAMILIES.items():
    if fams and fam not in fams: continue
    if not fams and fam[:2] in ('F8', 'F9'): continue
    for name, g, kw in P:
        if (fam, name) in done: continue
        A = sp.csr_matrix(g(m, **kw)); t0 = time.time(); o = dict(fam=fam, prob=name, m=m, method='AIR')
        try:
            ml = TG.ml_E(A, 'AIR'); Q, P0, R0, qa = TG.complement(A, 'AIR', ml, 'cf'); C = np.flatnonzero(ml.levels[0].splitting)
            o['rho_QQC'] = TB.twin_mixed(A, Q, P0, R0, [], [('q', 'f'), ('q', 'f'), ('c', 'f')], Conly=C)
        except Exception as ex: o['err'] = repr(ex)[:120]
        o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
