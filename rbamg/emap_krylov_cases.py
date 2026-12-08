"""E vs twins as GMRES(30) preconditioners (strict WU incl. Gram-Schmidt) on the strongest cases. usage: out.jsonl ms"""
import sys, json, time, numpy as np, pyamg, warnings, emap as E, emap_problems as PP
from emap_krylov import run_k
from emap_cases import CASES
from emap_cases_fgs import MORE
from emap_pwr_scaling import TW as PWTW
warnings.filterwarnings('ignore')
L = E.LADDER
PWC = [('pw_aniso4', 'PW', PP.aniso, dict(eps=1e-4, theta=0.0)), ('pw_heatflux', 'PW', PP.heatflux, dict(eps=1e-6))]
if __name__ == '__main__':
    out, ms = sys.argv[1], list(map(int, sys.argv[2].split(',')))
    for m in ms:
        jobs = [(k, me, g, p, [('E', me, {}), ('twin J', me, L['tw E k2 R1 post']), ('twin JG', me, L['tw JG'])]) for k, t, me, g, p in CASES + MORE] + \
               [(k, me, g, p, [('PW', 'PW', {}), ('SA', 'SA', {}), ('PW twin', 'PWr', PWTW)]) for k, me, g, p in PWC]
        for key, meth, gen, par, V in jobs:
            A = gen(m, **par)
            for v, mm, r in V:
                t0 = time.time(); o = run_k(A, mm, r, maxit=300); o.update(case=key, m=m, v=v, t=time.time() - t0)
                open(out, 'a').write(json.dumps(o) + '\n')
                print('%4d %-13s %-8s %s it %3s WU %6.0f oc %.2f' % (m, key, v, 'OK ' if o.get('ok') else 'BAD', o.get('it'), o.get('wu', 0), o.get('oc', 0)), flush=True)
