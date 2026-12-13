"""Join tg_pysmooth (flowed P, R + pyamg smoothing) with tg_nopost (flowed method as used; pyamg as shipped)."""
import glob, json
import numpy as np
import tg_nopost_summary as S


def load(pat):
    return {(r['fam'], r['prob'], r['method']): r for f in sorted(glob.glob(pat)) for r in map(json.loads, open(f)) if 'err' not in r}


if __name__ == '__main__':
    py = load('results_tg_pysmooth_m32.jsonl.part*')
    nb = load('results_tg_nopost_m32.jsonl.part*'); nb.update(load('results_tg_nopost_ns_m32.jsonl.part*'))
    keys = sorted(k for k in py if k in nb)
    V = (('ours as used (line-block GS on A and Q)', 'tw', 'full'), ('ours as used, no post', 'tw', 'nopost'),
         ('flowed P,R + pyamg smoothing', 'py', 'full'), ('flowed P,R + pyamg smoothing, no post', 'py', 'nopost'),
         ('pyamg as shipped', 'pa', 'full'))
    out = open('results_tg_pysmooth.md', 'w'); p = lambda *a: (print(*a), print(*a, file=out))
    p('# Two-grid, m = 32: flowed transfers with pyamg\'s pre/post smoothing\n')
    for title, sel in (('symmetric (aniso, jump)', lambda k: k[0] in ('F1 aniso', 'F2 jump')),
                       ('nonsymmetric (convdiff, transport, heatflux)', lambda k: k[0] not in ('F1 aniso', 'F2 jump'))):
        for air in (False, True):
            ks = [k for k in keys if sel(k) and (k[2] == 'AIR') == air]
            if not ks: continue
            p('## %s, %s (%d pairs)\n' % (title, 'AIR' if air else 'RS, RSd, SA, UA, PW', len(ks)))
            p('| cycle | median rho | rho >= 0.5 | median W/cycle | median W/digit |'); p('|---|---|---|---|---|')
            for lab, t, v in V:
                d = nb if t != 'py' else py
                r = np.array([d[k]['%s_%s' % (t, v)] for k in ks]); W = np.array([d[k]['W%s_%s' % (t, v)] for k in ks])
                wd = np.median([S.wpd(w, q) for w, q in zip(W, r)])
                p('| %s | %.3f | %d | %.2f | %s |' % (lab, np.median(r), (r >= .5).sum(), np.median(W), '%.1f' % wd if np.isfinite(wd) else 'inf'))
            a = np.array([S.wpd(nb[k]['Wtw_full'], nb[k]['tw_full']) for k in ks]); b = np.array([S.wpd(py[k]['Wpy_full'], py[k]['py_full']) for k in ks])
            c = np.array([S.wpd(nb[k]['Wpa_full'], nb[k]['pa_full']) for k in ks])
            p('\npyamg smoothing vs ours (W/digit, per pair): median ratio %.2f, ours better by >10%% on %d, pyamg smoothing better on %d;'
              % (np.median(b / a), (b > 1.1 * a).sum(), (b < .9 * a).sum()))
            p('flowed P,R + pyamg smoothing vs pyamg as shipped: median ratio %.2f, better on %d, worse on %d\n'
              % (np.median(b / c), (b < .9 * c).sum(), (b > 1.1 * c).sum()))
