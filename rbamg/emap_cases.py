"""Strongest E -> E' cases: E vs its default twin, with residual histories, at m = 32..256.
usage: python emap_cases.py out.jsonl ms"""
import sys, json, time, warnings, numpy as np
import emap as E, emap_problems as PP
warnings.filterwarnings('ignore')
CASES = [('heatflux_air', 'anisotropic heat flux, eps=1e-6', 'AIR', PP.heatflux, dict(eps=1e-6)),
         ('aniso_air', 'aligned anisotropy, eps=1e-4', 'AIR', PP.aniso, dict(eps=1e-4, theta=0.0)),
         ('aniso_rs', 'rotated anisotropy, eps=1e-2, theta=pi/8', 'RS', PP.aniso, dict(eps=1e-2, theta=np.pi / 8)),
         ('stag_rs', 'upwind transport, stagnation', 'RS', PP.transport, dict(kind='stagnation'))]
TWIN = E.LADDER['tw E k2 R1 post']
if __name__ == "__main__":
    out, ms = sys.argv[1], list(map(int, sys.argv[2].split(',')))
    for m in ms:
        for key, title, meth, gen, par in CASES:
            A = gen(m, **par)
            for v, rung in (('E', {}), ('twin', TWIN)):
                t0 = time.time(); r = E.run(A, meth, rung, maxit=150, hist=True)
                r.update(case=key, title=title, method=meth, m=m, n=A.shape[0], v=v, t=time.time() - t0)
                open(out, 'a').write(json.dumps(r) + '\n')
                print(key, m, v, r.get('ok'), r.get('cyc'), '%.0f' % r.get('wu', 0), '%.0fs' % r['t'], flush=True)
