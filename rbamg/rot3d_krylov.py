import sys, json, numpy as np, warnings, emap as E, emap_problems as PP, emap_krylov as K
warnings.filterwarnings('ignore')
L = E.LADDER
for m in map(int, sys.argv[1].split(',')):
    A = PP.aniso3d_rot(m, eps=1e-3)
    for meth, lab, r in (('SA', 'E', {}), ('RS', 'E', {}), ('RS', 'tw FGS', L['tw FGS'])):
        o = K.run_k(A, meth, r); o.update(m=m, method=meth, rung=lab)
        open('results_rot3d_krylov.jsonl', 'a').write(json.dumps(o, default=float) + '\n')
        print(m, meth, lab, 'GMRES', 'OK ' if o.get('ok') else 'BAD', o.get('it'), 'WU %.0f' % o.get('wu', 0), o.get('err', ''), flush=True)
