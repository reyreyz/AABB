"""payoff with setup: for each problem of the m=64 sweep, total (setup flops + solve) WU of every E and twin"""
import sys, json, numpy as np, warnings, emap as E, emap_problems as PP, setup_flops as SF
warnings.filterwarnings('ignore')
m = int(sys.argv[1]); out = 'results_setup_sweep_m%d.jsonl' % m; L = E.LADDER
V = [(meth, 'E', {}) for meth in ('RS', 'RSd', 'AIR', 'PW', 'SA')] + [(meth, rg, L[rg]) for meth in ('RS', 'RSd', 'AIR') for rg in ('tw JG',)] \
    + [('PWr', 'PW tw k4 PT', dict(__import__('emap_pwr_scaling').TW, k=4, R='PT'))]
for fam, P in PP.FAMILIES.items():
    if fam.startswith('F8') or fam.startswith('F9'): continue
    for name, g, kw in P:
        if len(sys.argv) > 2 and not any(t in fam + ' ' + name for t in sys.argv[2].split('|')): continue
        A = g(m, **kw); b = A @ np.random.default_rng(0).standard_normal(A.shape[0])
        for meth, lab, r in V:
            try:
                SF.FL[0] = 0; levs, lu, Ac = E.build(A, meth, r); swu = SF.FL[0] / A.nnz
                x, res, wus = E.Solver(levs, lu, Ac).solve(b, 1e-8, 200); ok = bool(res[-1] < 1e-8)
                o = dict(fam=fam, prob=name, method=meth, rung=lab, ok=ok, cyc=len(res) - 1, solve=float(wus[-1]), setup=float(swu))
            except Exception as ex: o = dict(fam=fam, prob=name, method=meth, rung=lab, ok=False, err=repr(ex)[:80])
            open(out, 'a').write(json.dumps(o) + '\n')
        print(fam, name, 'done', flush=True)
