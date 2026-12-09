"""Multilevel E' (recursive sparse twin, V(pre,post) cycle) vs multilevel baselines ML-E, ML-E_blk, ML-E_blkfull (AIR), ML-E_ff.
Cases: the most promising two-grid pairs (top 4 per method by rho(E_best)/rho(sparse E') among pairs with E_best >= 0.1, 2D m=64).
Per solver: levels, operator/grid complexity, work per cycle W (nnz(A_0) units), asymptotic V-cycle factor rho, cycles to 1e-8.
usage: python ml_twin_run.py out.jsonl m part nparts [afilt]
  with a 5th argument: O(n) configuration only (local subdomain flow, coarse filtering at tol afilt; 0 = none), twin only."""
import sys, os, json, time, numpy as np, scipy.sparse as sp, emap_problems as PP, ml_twin as MT

CASES = [('F3 convdiff', 'recirc eps1e-04', 'RS'), ('F1 aniso', 'eps1e-04 th0.79', 'RS'), ('F1 aniso', 'eps1e-04 th0.39', 'RS'), ('F5 heatflux', 'eps1e-03', 'RS'),
         ('F3 convdiff', 'recirc eps1e-04', 'RSd'), ('F1 aniso', 'eps1e-04 th0.39', 'RSd'), ('F1 aniso', 'eps1e-04 th0.79', 'RSd'), ('F5 heatflux', 'eps1e-03', 'RSd'),
         ('F2 jump', 'checker c1e+02', 'AIR'), ('F2 jump', 'checker c1e+06', 'AIR'), ('F2 jump', 'layers c1e+02', 'AIR'), ('F1 aniso', 'eps1e-04 th0.39', 'AIR'),
         ('F2 jump', 'checker c1e+02', 'SA'), ('F2 jump', 'checker c1e+06', 'SA'), ('F1 aniso', 'eps1e-02 th0.39', 'SA'), ('F3 convdiff', 'recirc eps1e-04', 'SA'),
         ('F4 transport', 'jump', 'UA'), ('F3 convdiff', 'const eps1e+00', 'UA'), ('F2 jump', 'lognormal c1e+02', 'UA'), ('F2 jump', 'checker c1e+02', 'UA'),
         ('F3 convdiff', 'recirc eps1e+00', 'PW'), ('F3 convdiff', 'const eps1e+00', 'PW'), ('F3 convdiff', 'recirc eps1e-04', 'PW'), ('F1 aniso', 'eps1e+00 th0.00', 'PW')]
G = {f: {n: (g, kw) for n, g, kw in P} for f, P in PP.FAMILIES.items()}
if os.environ.get('PROBSRC') == 'pyamg':          # replace own assemblies by pyamg-library ones where pyamg has them
    import problems_pyamg as PL
    for (f_, n_), gk in PL.MAP.items(): G[f_][n_] = gk

if __name__ == '__main__':
    out, m, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); MC = 50
    ON = len(sys.argv) > 5; AUTO = ON and sys.argv[5] == 'auto'; AF = 0.0 if AUTO or not ON else float(sys.argv[5])
    done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
    SEL = os.environ.get('CASESEL')
    cases = [c for c in CASES if not SEL or ('%s|%s|%s' % c) in SEL.split(';')]
    for fam, name, meth in cases[part::nparts]:
        if (fam, name, meth) in done: continue
        g, kw = G[fam][name]; A = sp.csr_matrix(g(m, **kw)); o = dict(fam=fam, prob=name, method=meth, m=m, n=A.shape[0])
        def rec(lab, f):
            t0 = time.time()
            try:
                cyc, st = f(); rho, its = MT.measure(cyc, A); st.update(rho=rho, its=its)
            except Exception as ex: st = dict(err=repr(ex)[:120])
            st['t'] = round(time.time() - t0, 1); o[lab] = st
        def tw():
            if AUTO:
                T, info = MT.twin_auto(A, meth, max_coarse=MC); st = T.stats(); st.update(auto=info); return T.cycle, st
            T = MT.TwinML(A, meth, max_coarse=MC, local=ON, afilt=AF, fmode='path'); return T.cycle, T.stats()
        def base(kind):
            def f():
                ml = MT.ml_full(A, meth, MC)
                if kind == 'blk': MT.set_blk(ml, meth)
                if kind == 'blkfull': MT.set_blk(ml, meth, full=True)
                if kind == 'ff': MT.set_ff(ml, meth)
                return MT.pyamg_cycle(ml), MT.ml_work(ml, meth, kind)
            return f
        if not (os.environ.get('SKIPTW') and not ON): rec('tw', tw)
        for kind in ([] if ON else ['E', 'blk'] + (['blkfull'] if meth == 'AIR' else []) + ['ff']): rec(kind, base(kind))
        if ON: o.update(local=True, afilt='auto' if AUTO else AF)
        open(out, 'a').write(json.dumps(o) + '\n')
        print(json.dumps({k: ({kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in o.items()}), flush=True)
