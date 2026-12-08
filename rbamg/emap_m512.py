"""m=512 check of the strongest E -> E' cases (stationary V-cycle).  usage: out.jsonl m"""
import sys, json, time, numpy as np, warnings, emap as E, emap_problems as PP
from emap_pwr_scaling import TW as PWTW
warnings.filterwarnings('ignore')
L = E.LADDER
JOBS = [('heatflux_air', 'AIR', PP.heatflux, dict(eps=1e-6), [('E', 'AIR', {}), ('twin JG', 'AIR', L['tw JG'])]),
        ('aniso_rs', 'RS', PP.aniso, dict(eps=1e-2, theta=np.pi / 8), [('E', 'RS', {}), ('twin JG', 'RS', L['tw JG'])]),
        ('stag_rs', 'RS', PP.transport, dict(kind='stagnation'), [('E', 'RS', {}), ('twin JG', 'RS', L['tw JG'])]),
        ('heatflux_rs', 'RS', PP.heatflux, dict(eps=1e-6), [('E', 'RS', {}), ('twin JG', 'RS', L['tw JG'])]),
        ('pw_aniso4', 'PW', PP.aniso, dict(eps=1e-4, theta=0.0), [('PW', 'PW', {}), ('SA', 'SA', {}), ('PW twin', 'PWr', PWTW)]),
        ('pw_heatflux', 'PW', PP.heatflux, dict(eps=1e-6), [('PW', 'PW', {}), ('SA', 'SA', {}), ('PW twin', 'PWr', PWTW)])]
out, m = sys.argv[1], int(sys.argv[2])
for key, _, gen, par, V in JOBS:
    A = gen(m, **par)
    for v, meth, r in V:
        t0 = time.time(); o = E.run(A, meth, r, maxit=200); o.update(case=key, m=m, n=A.shape[0], v=v, t=time.time() - t0)
        open(out, 'a').write(json.dumps(o) + '\n')
        print('%4d %-13s %-8s %s cyc %3s WU %6.0f oc %.2f %.0fs' % (m, key, v, 'OK ' if o.get('ok') else 'BAD', o.get('cyc'), o.get('wu', 0), o.get('oc', 0), o['t']), flush=True)
