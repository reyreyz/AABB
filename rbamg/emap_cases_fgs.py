"""C/F twins with F-point GS (flow M = truncated Neumann of (D_ff+L_ff)^-1, twin smoother = F-GS fwd pre / bwd post)
vs the Jacobi F-relaxation twin and E, on the strongest cases.  usage: out.jsonl ms"""
import sys, json, time, numpy as np, warnings, emap as E, emap_problems as PP
from emap_cases import CASES
warnings.filterwarnings('ignore')
L = E.LADDER
MORE = [('lognormal_rs', 'lognormal FV, RS', 'RS', PP.jump, dict(layout='lognormal')), ('heatflux_rs', 'heat flux eps=1e-6, RS', 'RS', PP.heatflux, dict(eps=1e-6))]
V = [('E', {}), ('twin J', L['tw E k2 R1 post']), ('twin FGS', dict(L['tw E k2 R1 post'], twgs=1, flowM='fgs3', nu=1, nupost=1)),
     ('twin FGS k1', dict(L['tw E k2 R1 post'], twgs=1, flowM='fgs3', k=1, nu=1, nupost=1))]
if __name__ == '__main__':
    out, ms = sys.argv[1], list(map(int, sys.argv[2].split(',')))
    for m in ms:
        for key, title, meth, gen, par in CASES + MORE:
            A = gen(m, **par)
            for v, r in V:
                t0 = time.time(); o = E.run(A, meth, r, maxit=200, hist=True); o.update(case=key, title=title, method=meth, m=m, n=A.shape[0], v=v, t=time.time() - t0)
                open(out, 'a').write(json.dumps(o) + '\n')
                print('%4d %-13s %-12s %s cyc %3s WU %6.0f oc %.2f %.0fs' % (m, key, v, 'OK ' if o.get('ok') else 'BAD', o.get('cyc'), o.get('wu', 0), o.get('oc', 0), o['t']), flush=True)
