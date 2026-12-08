"""setup-inclusive scaling of the cheap twin (JG k1 drop .1) vs E and SA/AIR on heat flux and rotated anisotropy"""
import sys, json, numpy as np, warnings, emap as E, emap_problems as PP, setup_flops as SF
warnings.filterwarnings('ignore')
JG = E.LADDER['tw JG']; CH = dict(JG, k=1, drop=0.1)
for m in map(int, sys.argv[1].split(',')):
    for name, A in (('heat flux', PP.heatflux(m, eps=1e-6)), ('rot aniso 1e-2', PP.aniso(m, eps=1e-2, theta=np.pi / 8))):
        b = A @ np.random.default_rng(0).standard_normal(A.shape[0])
        for meth, lab, r in (('RS', 'E', {}), ('AIR', 'E', {}), ('SA', 'E', {}), ('RS', 'tw JG', JG), ('RS', 'cheap', CH)):
            SF.FL[0] = 0; levs, lu, Ac = E.build(A, meth, r); swu = SF.FL[0] / A.nnz
            x, res, wus = E.Solver(levs, lu, Ac).solve(b, 1e-8, 300); ok = res[-1] < 1e-8
            o = dict(m=m, prob=name, method=meth, v=lab, ok=bool(ok), cyc=len(res) - 1, solve=float(wus[-1]), setup=float(swu))
            open('results_cheap_scaling.jsonl', 'a').write(json.dumps(o) + '\n')
            print('m=%d %-15s %-4s %-6s %s cyc %3d solve %5.0f setup %5.0f total %5.0f' % (m, name, meth, lab, 'OK ' if ok else 'BAD', len(res) - 1, wus[-1], swu, wus[-1] + swu), flush=True)
