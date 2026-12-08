"""3D rotated Q1 anisotropy: scaling of best literature E (SA, PW, RS) vs RS twins"""
import sys, json, time, numpy as np, warnings, emap as E, emap_problems as PP
warnings.filterwarnings('ignore')
L = E.LADDER
for m in map(int, sys.argv[1].split(',')):
    A = PP.aniso3d_rot(m, eps=1e-3)
    for meth, lab, r in (('SA', 'E', {}), ('PW', 'E', {}), ('RS', 'E', {}), ('RS', 'tw JG', L['tw JG']), ('RS', 'tw FGS', L['tw FGS'])):
        t0 = time.time(); o = E.run(A, meth, r, maxit=300); o.update(m=m, n=A.shape[0], method=meth, rung=lab, t=time.time() - t0)
        open('results_rot3d_scaling.jsonl', 'a').write(json.dumps(o) + '\n')
        print(m, meth, lab, 'OK ' if o.get('ok') else 'BAD', o.get('cyc'), 'WU %.0f oc %.2f %.0fs' % (o.get('wu', 0), o.get('oc', 0), o['t']), o.get('err', ''), flush=True)
