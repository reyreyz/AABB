import sys, json, numpy as np, pyamg, warnings, emap_q as EQ, emap as E, emap_problems as PP, setup_flops as SF
warnings.filterwarnings('ignore')
for m in map(int, sys.argv[1].split(',')):
    for name, A in (('poisson', pyamg.gallery.poisson((m, m)).tocsr()), ('rot aniso 1e-2', PP.aniso(m, eps=1e-2, theta=np.pi / 8)),
                    ('aligned aniso 1e-4', PP.aniso(m, eps=1e-4, theta=0.0)), ('heat flux', PP.heatflux(m, eps=1e-6))):
        for meth in ('SA', 'PW'):
            SF.FL[0] = 0; o = E.run(A, meth, {}, maxit=300); su = SF.FL[0] / A.nnz
            o.update(m=m, prob=name, v='E ' + meth, setup=su); open('results_emap_q_core_scal.jsonl', 'a').write(json.dumps(o) + '\n')
            print('m=%d %-18s %-16s %s cyc %3s WU %5.0f setup %4.0f total %5.0f oc %.2f' % (m, name, 'E ' + meth, 'OK ' if o.get('ok') else 'BAD', o.get('cyc'), o.get('wu', 0), su, o.get('wu', 0) + su, o.get('oc', 0)), flush=True)
        for core in (0, 1):
            for drop in (0.1, 0.2):
                o = EQ.run(A, 'PW', maxit=300, core=core, k=2, drop=drop); v = 'Q r=%d drop%.1f' % (core, drop)
                o.update(m=m, prob=name, v=v); open('results_emap_q_core_scal.jsonl', 'a').write(json.dumps(o) + '\n')
                print('m=%d %-18s %-16s %s cyc %3s WU %5.0f setup %4.0f total %5.0f oc %.2f P nnz/col %.1f' % (m, name, v, 'OK ' if o['ok'] else 'BAD', o['cyc'], o['wu'], o['setup'], o['wu'] + o['setup'], o['oc'], o['Pnnz']), flush=True)
