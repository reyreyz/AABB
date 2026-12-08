import sys, json, numpy as np, warnings, emap as E, emap_problems as PP, setup_flops as SF
warnings.filterwarnings('ignore')
m = int(sys.argv[1]); JG = E.LADDER['tw JG']
cases = [('heat flux', 'RS', PP.heatflux(m, eps=1e-6)), ('rot aniso 1e-2 th.39', 'RS', PP.aniso(m, eps=1e-2, theta=np.pi / 8)),
         ('stagnation', 'AIR', PP.transport(m, kind='stagnation')), ('aniso 1e-2 th.79', 'RSd', PP.aniso(m, eps=1e-2, theta=np.pi / 4)),
         ('aniso 1e-4 th.79', 'RS', PP.aniso(m, eps=1e-4, theta=np.pi / 4))]
for name, meth, A in cases:
    b = A @ np.random.default_rng(0).standard_normal(A.shape[0])
    for lab, r in (('E', {}), ('JG', JG), ('JG drop.15', dict(JG, drop=0.15)), ('JG k1 PT', dict(JG, k=1, R='PT')), ('JG k1 drop.1', dict(JG, k=1, drop=0.1)), ('JG k1 tR0', dict(JG, k=1, tR=0))):
        SF.FL[0] = 0; levs, lu, Ac = E.build(A, meth, r); swu = SF.FL[0] / A.nnz
        x, res, wus = E.Solver(levs, lu, Ac).solve(b, 1e-8, 300); ok = res[-1] < 1e-8
        o = dict(m=m, prob=name, method=meth, v=lab, ok=bool(ok), cyc=len(res) - 1, solve=float(wus[-1]), setup=float(swu))
        open('results_setup_reduce2d.jsonl', 'a').write(json.dumps(o) + '\n')
        print('m=%d %-20s %-4s %-13s %s cyc %3d solve %5.0f setup %5.0f total %5.0f' % (m, name, meth, lab, 'OK ' if ok else 'BAD', len(res) - 1, wus[-1], swu, wus[-1] + swu), flush=True)
