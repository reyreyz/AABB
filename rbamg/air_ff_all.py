"""AIR twin with F-relaxation by two same-direction GS sweeps on A_FF (post only, matching AIR's post-only F-F-C smoothing).
Rationale: E' is block triangular in [P* Q], rho(E') = rho(S_Q). For upwind-type A_FF symmetric GS (f then b) is a poor
choice: two sweeps in one direction give rho(GS)^2-like contraction, and forward/backward give the same rho (checked).
usage: python air_ff_all.py out.jsonl m [families]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, emap_problems as PP
out, m = sys.argv[1], int(sys.argv[2]); fams = sys.argv[3].split('|') if len(sys.argv) > 3 else None
done = {(d['fam'], d['prob']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
for fam, P in PP.FAMILIES.items():
    if fams and fam not in fams: continue
    if not fams and fam[:2] in ('F8', 'F9'): continue
    for name, g, kw in P:
        if (fam, name) in done: continue
        t0 = time.time(); A = sp.csr_matrix(g(m, **kw)); o = dict(fam=fam, prob=name, m=m, n=A.shape[0], method='AIR')
        try:
            ml = TG.ml_E(A, 'AIR'); o['rhoE'] = TG.rho_E(A, ml); Q, P0, R0, qa = TG.complement(A, 'AIR', ml, 'cf')
            for s in ('ff', 'bb'): o['rho_cf_Q' + s] = TG.twin_TG(A, Q, P0, R0, qa, ((), tuple(s)), 'Q', ml)[0]
        except Exception as ex: o['err'] = repr(ex)[:100]
        o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
