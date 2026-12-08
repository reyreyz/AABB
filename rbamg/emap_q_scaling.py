"""Q-twin (complement Q = spanning-tree basis of ker T^T, block-GS smoother on Q^T A Q) vs SA / PW, m = 64, 128, 256"""
import sys, json, numpy as np, pyamg, warnings, emap_q as EQ, emap as E, emap_problems as PP, setup_flops as SF
warnings.filterwarnings('ignore')
probs = [('rot aniso 1e-2', lambda m: PP.aniso(m, eps=1e-2, theta=np.pi / 8)), ('aligned aniso 1e-4', lambda m: PP.aniso(m, eps=1e-4, theta=0.0)),
         ('heat flux', lambda m: PP.heatflux(m, eps=1e-6)), ('poisson', lambda m: pyamg.gallery.poisson((m, m)).tocsr())]
for m in map(int, sys.argv[1].split(',')):
    for name, g in probs:
        A = g(m)
        for meth in ('SA', 'PW'):
            SF.FL[0] = 0; o = E.run(A, meth, {}, maxit=300); su = SF.FL[0] / A.nnz
            o.update(m=m, prob=name, v='E ' + meth, setup=su); open('results_emap_q.jsonl', 'a').write(json.dumps(o) + '\n')
            print('m=%d %-18s %-22s %s cyc %3s WU %5.0f setup %4.0f total %5.0f oc %.2f' % (m, name, 'E ' + meth, 'OK ' if o.get('ok') else 'BAD', o.get('cyc'), o.get('wu', 0), su, o.get('wu', 0) + su, o.get('oc', 0)), flush=True)
        for kind in ('PW', 'SA25'):
            for lab, kw in (('k0 (P=T)', dict(k=0)), ('k2 drop.05', dict(k=2, drop=0.05)), ('k2 drop.2', dict(k=2, drop=0.2))):
                try: o = EQ.run(A, kind, maxit=300, **kw)
                except Exception as ex: o = dict(ok=False, err=repr(ex)[:80], cyc=None, wu=0, setup=0, oc=0, Pnnz=0)
                v = 'Q-twin %s %s' % (kind, lab); o.update(m=m, prob=name, v=v); open('results_emap_q.jsonl', 'a').write(json.dumps(o) + '\n')
                print('m=%d %-18s %-22s %s cyc %3s WU %5.0f setup %4.0f total %5.0f oc %.2f P nnz/col %.1f %s' % (m, name, v, 'OK ' if o['ok'] else 'BAD', o['cyc'], o['wu'], o['setup'], o['wu'] + o['setup'], o['oc'], o['Pnnz'], o.get('err', '')), flush=True)
