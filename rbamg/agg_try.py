import sys, numpy as np, pyamg, warnings, emap as E, emap_problems as PP
warnings.filterwarnings('ignore')
m = int(sys.argv[1])
probs = [('poisson', pyamg.gallery.poisson((m, m)).tocsr()), ('aniso2 pi/8', PP.aniso(m, eps=1e-2, theta=np.pi / 8)),
         ('lognormal', PP.jump(m, layout='lognormal')), ('checker', PP.jump(m))]
base = dict(twin=1, twgs=1, start='inj', R='PT', tP=1, nu=1, nupost=1)
V = [('E', {}), ('UA', {})] + [('tw gs%d k%d d%.2f' % (p, k, dr), dict(base, flowM='gs%d' % p, k=k, drop=dr))
                               for p in (2, 3) for k in (1, 2) for dr in (0.02, 0.05)] + [('tw jac k2 d.05', dict(base, k=2, drop=0.05))]
for name, A in probs:
    for v, r in V:
        meth = 'UA' if v == 'UA' else 'SA'; r = r if v != 'UA' else {}
        o = E.run(A, meth, r, maxit=150)
        print('%-12s %-18s %-5s %4s %7.0f oc=%.2f %s' % (name, v, o.get('ok'), o.get('cyc'), o.get('wu', 0), o.get('oc', 0), o.get('err', '')), flush=True)
