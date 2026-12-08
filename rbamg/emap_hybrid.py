"""Hybrid twin: flow (4.5)/(3.4) with Jacobi F-relaxation M (the fixed points W* = -A_ff^-1 A_fc and the ideal R do not
depend on M), twin smoother F-point GS (forward pre / backward post).  C/F methods and PW with root dual.
usage: out.jsonl ms"""
import sys, json, time, numpy as np, pyamg, warnings, emap as E, emap_problems as PP
from emap_cases import CASES
from emap_cases_fgs import MORE
warnings.filterwarnings('ignore')
L = E.LADDER
HY = dict(L['tw E k2 R1 post'], twgs=1, nu=1, nupost=1)              # Jacobi flow, F-GS smoother
PWC = [('pw_poisson', 'Poisson, PW', 'PWr', lambda m: pyamg.gallery.poisson((m, m)).tocsr(), {}),
       ('pw_aniso4', 'aligned aniso 1e-4, PW', 'PWr', PP.aniso, dict(eps=1e-4, theta=0.0)),
       ('pw_lognormal', 'lognormal, PW', 'PWr', PP.jump, dict(layout='lognormal')),
       ('pw_heatflux', 'heat flux, PW', 'PWr', PP.heatflux, dict(eps=1e-6)),
       ('pw_aniso2', 'aniso 1e-2 pi/8, PW', 'PWr', PP.aniso, dict(eps=1e-2, theta=np.pi / 8))]
V = [('twin JG', HY), ('twin JG nu2', dict(HY, nu=2))]
if __name__ == '__main__':
    out, ms = sys.argv[1], list(map(int, sys.argv[2].split(',')))
    for m in ms:
        for key, title, meth, gen, par in CASES + MORE + PWC:
            A = gen(m, **par) if par else gen(m)
            for v, r in V:
                t0 = time.time(); o = E.run(A, meth, r, maxit=200); o.update(case=key, method=meth, m=m, n=A.shape[0], v=v, t=time.time() - t0)
                open(out, 'a').write(json.dumps(o) + '\n')
                print('%4d %-13s %-12s %s cyc %3s WU %6.0f oc %.2f' % (m, key, v, 'OK ' if o.get('ok') else 'BAD', o.get('cyc'), o.get('wu', 0), o.get('oc', 0)), flush=True)
