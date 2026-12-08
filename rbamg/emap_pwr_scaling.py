"""Scaling of E = pairwise aggregation (Notay) and its twin with root dual + F-point GS, vs SA.  usage: out.jsonl ms"""
import sys, json, time, numpy as np, pyamg, warnings, emap as E, emap_problems as PP
warnings.filterwarnings('ignore')
L = E.LADDER
TW = dict(L['tw E k2 R1 post'], twgs=1, flowM='fgs3', nu=1, nupost=1)
PROBS = [('poisson', lambda m: pyamg.gallery.poisson((m, m)).tocsr()), ('aniso2', lambda m: PP.aniso(m, eps=1e-2, theta=np.pi / 8)),
         ('aniso4', lambda m: PP.aniso(m, eps=1e-4, theta=0.0)), ('lognormal', lambda m: PP.jump(m, layout='lognormal')),
         ('heatflux', lambda m: PP.heatflux(m, eps=1e-6))]
V = [('PW', 'PW', {}), ('SA', 'SA', {}), ('PW twin', 'PWr', TW), ('PW twin k1', 'PWr', dict(TW, k=1))]
if __name__ == '__main__':
    out, ms = sys.argv[1], list(map(int, sys.argv[2].split(',')))
    for m in ms:
        for name, gen in PROBS:
            A = gen(m)
            for v, meth, r in V:
                t0 = time.time(); o = E.run(A, meth, r, maxit=200); o.update(prob=name, m=m, n=A.shape[0], v=v, t=time.time() - t0)
                open(out, 'a').write(json.dumps(o) + '\n')
                print('%4d %-9s %-11s %s cyc %3s WU %6.0f oc %.2f %.0fs' % (m, name, v, 'OK ' if o.get('ok') else 'BAD', o.get('cyc'), o.get('wu', 0), o.get('oc', 0), o['t']), flush=True)
