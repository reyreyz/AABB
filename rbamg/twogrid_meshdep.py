"""Mesh dependence of the final two-grid rules on non-trivial problems: m = 32, 48, 64.
Records rho_E, rho_E_blk (E with line-block GS, matched sweeps), rho_E' (final fixed rules, exact limit transfers).
usage: python twogrid_meshdep.py out.jsonl"""
import sys, os, json, time, numpy as np, scipy.sparse as sp, twogrid as TG, twogrid_blk as TB, emap_problems as PP
out = sys.argv[1]
CASES = [('F5 heatflux', 'eps1e-06'), ('F1 aniso', 'eps1e-02 th0.39'), ('F1 aniso', 'eps1e-04 th0.79'), ('F2 jump', 'checker c1e+06'),
         ('F3 convdiff', 'recirc eps1e-04'), ('F2 jump', 'lognormal c1e+06')]
PB = ([('p', 'f')] * 2, [('p', 'f')] * 2); CR = ([('p', 'f'), ('q', 'b')], [('q', 'b'), ('p', 'f')])
done = {(d['prob'], d['m'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
for m in (32, 48, 64):
    for fam, name in CASES:
        g, kw = [(g, kw) for n, g, kw in PP.FAMILIES[fam] if n == name][0]; A = sp.csr_matrix(g(m, **kw))
        sym = bool(abs(A - A.T).max() <= 1e-12 * abs(A).max())
        for meth in ('RS', 'AIR', 'SA', 'PW'):
            if (name, m, meth) in done: continue
            t0 = time.time(); o = dict(fam=fam, prob=name, m=m, method=meth)
            try:
                ml = TG.ml_E(A, meth); o['rhoE'] = TG.rho_E(A, ml); kind = 'cf' if meth in ('RS', 'AIR') else 'r0'
                Q, P0, R0, qa = TG.complement(A, meth, ml, kind)
                if meth == 'AIR':
                    C = np.flatnonzero(ml.levels[0].splitting)
                    o['rho_tw'] = TB.twin_mixed(A, Q, P0, R0, [], [('q', 'f'), ('q', 'f'), ('c', 'f')], Conly=C)
                    sw = ((), ('f', 'f')); Fo = np.flatnonzero(ml.levels[0].splitting == 0)
                else:
                    o['rho_tw'] = TB.twin_mixed(A, Q, P0, R0, *(PB if (meth == 'RS' or sym) else CR)); sw = (('f', 'f'), ('f', 'f')); Fo = None
                o['rhoE_blk'] = TB.E_blk(A, ml, sw, Fonly=Fo)
            except Exception as ex: o['err'] = repr(ex)[:120]
            o['t'] = time.time() - t0; open(out, 'a').write(json.dumps(o) + '\n'); print(json.dumps(o), flush=True)
