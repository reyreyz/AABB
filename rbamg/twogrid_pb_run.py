"""projected line-block twin, all methods (AIR: post-only ff on all of A): M' = (I - P* Phi) M_lineGS(A), ff|ff, r0 complement.
adds rho_twpb to rows of the blk sweep (merged in the final summary). usage: python twogrid_pb_run.py out.jsonl m [families]"""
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
            t0 = time.time(); o = dict(fam=fam, prob=name, m=m, method=meth)
            try:
                ml = TG.ml_E(A, meth); kind = 'cf' if meth in ('RS', 'RSd', 'AIR') else 'r0'
                Q, P0, R0, qa = TG.complement(A, meth, ml, kind)
                sw = ((), ('f', 'f')) if meth == 'AIR' else (('f', 'f'), ('f', 'f'))
                o['rho_twpb'] = TB.twin_projblk(A, Q, P0, R0, sw)
                if meth == 'AIR': o['rhoE_blkfull'] = TB.E_blk(A, ml, sw)      # E with the same full-A line GS
            except Exception as ex: o['err'] = repr(ex)[:120]
            o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
