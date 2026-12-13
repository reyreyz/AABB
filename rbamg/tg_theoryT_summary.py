"""The smoothing ladder at two levels (m = 32), flowed P, R fixed except in the pyamg baseline:
pyamg as shipped | flowed P,R + T | flowed P,R + T + Q-sweeps (the theory) | method's layout, pointwise | method as used."""
import glob, json
import numpy as np
import tg_nopost_summary as S


def load(pat):
    return {(r['fam'], r['prob'], r['method']): r for f in sorted(glob.glob(pat)) for r in map(json.loads, open(f)) if 'err' not in r}


if __name__ == '__main__':
    th = load('results_tg_theoryT_m32.jsonl.part*'); py = load('results_tg_pysmooth_m32.jsonl.part*')
    nb = load('results_tg_nopost_m32.jsonl.part*'); nb.update(load('results_tg_nopost_ns_m32.jsonl.part*'))
    keys = sorted(k for k in th if k in py and k in nb)
    L = (('pyamg as shipped (baseline P, R, T)', nb, 'pa', 'full'), ('flowed P, R + T', py, 'py', 'full'),
         ('flowed P, R + T + pointwise Q-sweeps (theory)', th, 'th', 'TQ'),
         ('flowed P, R, method layout, pointwise', th, 'th', 'point'), ('method as used (line-block)', nb, 'tw', 'full'))
    wd = lambda d, t, v, k: S.wpd(d[k]['W%s_%s' % (t, v)], d[k]['%s_%s' % (t, v)])
    out = open('results_tg_theoryT.md', 'w'); p = lambda *a: (print(*a), print(*a, file=out))
    p('# Two-grid smoothing ladder, m = 32\n')
    for title, sel in (('symmetric (aniso, jump)', lambda k: k[0] in ('F1 aniso', 'F2 jump')),
                       ('nonsymmetric (convdiff, transport, heatflux)', lambda k: k[0] not in ('F1 aniso', 'F2 jump'))):
        for air in (False, True):
            ks = [k for k in keys if sel(k) and (k[2] == 'AIR') == air]
            if not ks: continue
            p('## %s, %s (%d pairs)\n' % (title, 'AIR' if air else 'RS, RSd, SA, UA, PW', len(ks)))
            p('| cycle | median rho | rho >= 0.5 | median W/cycle | median W/digit | W/digit vs pyamg: better / worse |')
            p('|---|---|---|---|---|---|')
            base = np.array([wd(nb, 'pa', 'full', k) for k in ks])
            for lab, d, t, v in L:
                r = np.array([d[k]['%s_%s' % (t, v)] for k in ks]); W = np.array([d[k]['W%s_%s' % (t, v)] for k in ks])
                w = np.array([wd(d, t, v, k) for k in ks]); m = np.median(w)
                p('| %s | %.3f | %d | %.2f | %s | %d / %d |' % (lab, np.median(r), (r >= .5).sum(), np.median(W),
                  '%.1f' % m if np.isfinite(m) else 'inf', (w < .9 * base).sum(), (w > 1.1 * base).sum()))
            p('')
