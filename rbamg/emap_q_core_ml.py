"""multilevel Q-twin vs core radius: cycles, solve WU, setup WU, oc, P' width"""
import sys, json, numpy as np, pyamg, warnings, emap_q as EQ, emap_problems as PP
warnings.filterwarnings('ignore')
m = int(sys.argv[1]); kinds = sys.argv[2].split(',') if len(sys.argv) > 2 else ['PW', 'SA25']
probs = [('poisson', pyamg.gallery.poisson((m, m)).tocsr()), ('rot aniso 1e-2', PP.aniso(m, eps=1e-2, theta=np.pi / 8)),
         ('aligned aniso 1e-4', PP.aniso(m, eps=1e-4, theta=0.0)), ('heat flux', PP.heatflux(m, eps=1e-6))]
V = [('k2 drop.05', dict(k=2, drop=0.05)), ('k2 drop.2', dict(k=2, drop=0.2)), ('k2 ring1', dict(k=2, drop=0, ring=1)), ('k4 ring1', dict(k=4, drop=0, ring=1))]
for name, A in probs:
    for kind in kinds:
        for core in (0, 1, 'all'):
            for lab, kw in V:
                try: o = EQ.run(A, kind, maxit=300, core=core, **kw)
                except Exception as ex: o = dict(ok=False, err=repr(ex)[:80], cyc=None, wu=0, setup=0, oc=0, Pnnz=0)
                o.update(m=m, prob=name, kind=kind, core=str(core), v=lab); open('results_emap_q_core.jsonl', 'a').write(json.dumps(o) + '\n')
                print('m=%d %-18s %-4s r=%-3s %-10s %s cyc %3s WU %5.0f setup %4.0f total %5.0f oc %.2f P nnz/col %5.1f %s' % (m, name, kind, core, lab, 'OK ' if o['ok'] else 'BAD', o['cyc'], o['wu'], o['setup'], o['wu'] + o['setup'], o['oc'], o['Pnnz'], o.get('err', '')), flush=True)
