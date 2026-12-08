import sys, json, numpy as np, warnings, emap as E, emap_problems as PP, emap_krylov as K
warnings.filterwarnings('ignore')
L = E.LADDER
for m in map(int, sys.argv[1].split(',')):
    for wind in ('helical', 'recirc'):
        A = PP.convdiff3d(m, eps=1e-8, wind=wind)
        for meth, lab, r in (('AIR', 'E', {}), ('RS', 'E', {}), ('PW', 'E', {}), ('SA', 'E', {}), ('AIR', 'tw JG', L['tw JG']), ('RS', 'tw JG', L['tw JG']), ('RS', 'tw FGS', L['tw FGS'])):
            o = E.run(A, meth, r, maxit=200); k = K.run_k(A, meth, r)
            open('results_tr3d.jsonl', 'a').write(json.dumps(dict(m=m, wind=wind, method=meth, rung=lab, st=o, kr=k), default=float) + '\n')
            print(m, wind, meth, lab, 'V:', 'OK ' if o.get('ok') else 'BAD', o.get('cyc'), 'WU %.0f' % o.get('wu', 0), '| GMRES:', 'OK ' if k.get('ok') else 'BAD', k.get('it'), 'WU %.0f' % k.get('wu', 0), flush=True)
