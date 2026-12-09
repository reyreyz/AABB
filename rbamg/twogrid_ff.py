"""Two-grid E vs E' with fixed per-method twin rules (chosen once, applied to every problem), plus E with matched sweeps.

E      : pyamg method as shipped (its default smoothing).
E_ff   : same E hierarchy, sweeps matched to the twin: two forward GS sweeps pre and post
         (AIR: no pre, post = two forward GS sweeps on the F points only).
E'     : E(P*, R*, M'),  P* = (I - Q A_Q^-1 Q^T A) P0,  R* = R0 (I - A Q A_Q^-1 Q^T)
         RS, RSd    : C/F complement, M' = (I - P* Phi) M_GS, sweeps ff | ff         -> rho_tw
         AIR        : C/F complement, GS on A_FF, sweeps - | ff                     -> rho_tw
         SA, UA, PW : root complement (r0), M' = (I - P* Phi) M_GS, sweeps ff | ff  -> rho_tw ; GS on A_Q ff|ff -> rho_twQ
Two same-direction sweeps: forward and backward give the same rho (checked), so no wind-direction information is used.
usage: python twogrid_ff.py out.jsonl m [families]"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, pyamg, pyamg.relaxation.smoothing as PS
import twogrid as TG, emap_problems as PP
FF = ('gauss_seidel', {'sweep': 'forward', 'iterations': 2})

def E_ff(A, meth, ml):
    if meth == 'AIR':
        F = np.flatnonzero(ml.levels[0].splitting == 0).astype(np.int32)
        from pyamg.relaxation.relaxation import gauss_seidel_indexed
        lev = ml.levels[0]; lev.presmoother = lambda A, x, b: None
        lev.postsmoother = lambda A, x, b: gauss_seidel_indexed(A, x, b, F, iterations=2, sweep='forward')
    else: PS.change_smoothers(ml, FF, FF)
    return TG.rho_E(A, ml)

if __name__ == '__main__':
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
                    if meth == 'AIR': o['rho_tw'], o['Pw'] = TG.twin_TG(A, Q, P0, R0, qa, ((), ('f', 'f')), 'Q', ml)
                    else: o['rho_tw'], o['Pw'] = TG.twin_TG(A, Q, P0, R0, qa, (('f', 'f'), ('f', 'f')), 'proj', ml)
                    if kind == 'r0': o['rho_twQ'] = TG.twin_TG(A, Q, P0, R0, qa, (('f', 'f'), ('f', 'f')), 'Q', ml)[0]
                    o['rhoE_ff'] = E_ff(A, meth, ml)
                except Exception as ex: o['err'] = repr(ex)[:100]
                o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n')
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}), flush=True)
