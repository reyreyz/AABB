"""Summary of tg_nopost.py: two-grid factor and work per digit with and without post-smoothing."""
import glob, json, sys
import numpy as np

V = ('full', 'nopost', 'nopre', 'allpre')


def load(pat):
    rows = [json.loads(l) for f in sorted(glob.glob(pat)) for l in open(f)]
    return [r for r in rows if 'err' not in r], [r for r in rows if 'err' in r]


def wpd(W, r):
    return W / np.log10(1 / max(r, 1e-16)) if r < 1 else np.inf     # rho = 0 (nilpotent E): counted as 16 digits


def report(rows, title, out):
    p = lambda *a: print(*a, file=out)
    p('## ' + title + ' (%d pairs)\n' % len(rows))
    for who, tag in (('flowed method', 'tw'), ('pyamg as shipped', 'pa')):
        p('### ' + who + '\n')
        p('| variant | median rho | rho >= 1 | median W/cycle | median W/digit |')
        p('|---|---|---|---|---|')
        for v in V:
            r = np.array([x['%s_%s' % (tag, v)] for x in rows]); W = np.array([x['W%s_%s' % (tag, v)] for x in rows])
            d = np.array([wpd(w, q) for w, q in zip(W, r)])
            p('| %s | %.3f | %d | %.2f | %s |' % (v, np.median(r), (r >= 1).sum(), np.median(W),
                                                  '%.1f' % np.median(d) if np.isfinite(np.median(d)) else 'inf'))
        # pairwise: nopost against full
        a = np.array([wpd(x['W%s_full' % tag], x['%s_full' % tag]) for x in rows])
        b = np.array([wpd(x['W%s_nopost' % tag], x['%s_nopost' % tag]) for x in rows])
        rf = np.array([x['%s_full' % tag] for x in rows]); rn = np.array([x['%s_nopost' % tag] for x in rows])
        ok = np.isfinite(a) & np.isfinite(b)
        p('\nno post-smoothing vs full: rho ratio log(rho_nopost)/log(rho_full) median %.2f (1 = same per cycle, 0.5 = half the digits);'
          % np.median(np.log(rn[ok]) / np.log(rf[ok])))
        p('W/digit nopost better by >10%%: %d, within 10%%: %d, worse by >10%%: %d, nopost diverges/stalls where full converges: %d'
          % ((b[ok] < .9 * a[ok]).sum(), (abs(b[ok] / a[ok] - 1) <= .1).sum(), (b[ok] > 1.1 * a[ok]).sum(),
             (~np.isfinite(b) & np.isfinite(a)).sum()))
        # checks
        da = max(abs(x['%s_allpre' % tag] - x['%s_full' % tag]) for x in rows)
        sy = [x for x in rows if x['sym'] and x['method'] != 'AIR']
        ds = max(abs(x['%s_nopost' % tag] - x['%s_nopre' % tag]) for x in sy) if sy else 0
        p('check: max |rho_allpre - rho_full| = %.1e ; symmetric non-AIR pairs max |rho_nopost - rho_nopre| = %.1e\n' % (da, ds))
        p('| method | median rho full | median rho nopost | median W/digit full | median W/digit nopost |')
        p('|---|---|---|---|---|')
        for meth in ('RS', 'RSd', 'AIR', 'SA', 'UA', 'PW'):
            s = [x for x in rows if x['method'] == meth]
            if not s: continue
            f = lambda k: np.median([x[k] for x in s])
            g = lambda v: np.median([wpd(x['W%s_%s' % (tag, v)], x['%s_%s' % (tag, v)]) for x in s])
            p('| %s | %.3f | %.3f | %.1f | %.1f |' % (meth, f(tag + '_full'), f(tag + '_nopost'), g('full'), g('nopost')))
        p('')


if __name__ == '__main__':
    with open('results_tg_nopost.md', 'w') as out:
        print('# Two-grid: effect of removing the post-smoothing\n', file=out)
        for pat, t in (('results_tg_nopost_m32.jsonl.part*', '2D symmetric (aniso, jump), m = 32'),
                       ('results_tg_nopost_ns_m32.jsonl.part*', '2D nonsymmetric (convdiff, transport, heatflux), m = 32'),
                       ('results_tg_nopost_m10_3d.jsonl.part*', '3D, m = 10')):
            rows, errs = load(pat)
            if rows: report(rows, t, out)
            if errs: print('errors: %d %s\n' % (len(errs), [(e['prob'], e['method']) for e in errs]), file=out)
    print(open('results_tg_nopost.md').read())
