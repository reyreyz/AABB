"""Scaling of the multilevel flowed method with three coarse filters, n = 32^2 ... 256^2 (ml_scaling_run.py, local flow, tau = .005):
  old       'path': path rerouting on symmetric levels, strong redistribution on nonsymmetric levels   results_ml_scaling_filt2.jsonl
                                                                                                    + results_ml_scaling_filt_extra.jsonl
  galerkin  path rerouting only where A_l is symmetric and R_l = P_l^T, no filter elsewhere        results_ml_scaling_gal.jsonl
  none      no filter                                                                               results_ml_scaling_nf2.jsonl
                                                                                                    + results_ml_scaling_extra_nf.jsonl
Per pair and n: cycles to 1e-8, rho, W, oc; work per unknown to 1e-8 = W * cycles; fitted exponent of that work in n.
Writes results_ml_scaling_gal_summary.txt, latex/data/scalgal_*.dat, latex/data/scalgal_fig.tex, latex/data/scalgal_tab.tex."""
import json, os, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, 'latex', 'data')
key = lambda o: (o['fam'], o['prob'], o['method'])


def load(*pats, sub='tw'):
    D = {}
    for p in pats:
        for f in sorted(glob.glob(os.path.join(HERE, p))):
            for o in map(json.loads, open(f)):
                if sub in o and 'rho' in o[sub]: D[(key(o), o['m'])] = o[sub]
    return D


F = {'old': load('results_ml_scaling_filt2.jsonl*', 'results_ml_scaling_filt_extra.jsonl*'),
     'galerkin': load('results_ml_scaling_gal.jsonl*'),
     'none': load('results_ml_scaling_nf2.jsonl*', 'results_ml_scaling_extra_nf.jsonl*')}
TAGS = ('old', 'galerkin', 'none')
keys = []
for (k, m) in sorted(F['galerkin'], key=lambda x: x[1]):
    if k not in keys: keys.append(k)
ORDER = ['RS', 'RSd', 'SA', 'UA', 'PW', 'AIR']
keys.sort(key=lambda k: (ORDER.index(k[2]), k[0], k[1]))


def lab(k, tex=False):
    p = k[1].replace('eps1e+00 th0.00', 'Poisson')
    if tex:
        p = p.replace('eps1e-0', r'$\varepsilon{=}10^{-').replace(' th', r'}$, $\theta{=}').replace('c1e+0', r'$10^{')
        p = p + ('$' if p.count('$') % 2 else '')
        p = p.replace(r'$10^{2', r'$10^{2}$').replace(r'$10^{6', r'$10^{6}$').replace('}$$', '}$')
        p = p.replace(r'$\theta{=}0.00', r'$\theta{=}0$').replace(r'$\theta{=}0.39', r'$\theta{=}0.39$').replace(r'$\theta{=}0.79', r'$\theta{=}0.79$')
        p = p.replace('$$', '$')
    return '%s, %s %s' % (k[2], k[0].split(' ', 1)[1], p)


def work(s):
    return s['W'] * s['its'] if s.get('its') else np.inf


def fit(n, y):
    n, y = np.asarray(n, float), np.asarray(y, float); ok = np.isfinite(y)
    return np.polyfit(np.log(n[ok]), np.log(y[ok]), 1)[0] if ok.sum() == len(y) and len(y) > 1 else np.nan


def main():
    L = []; a = L.append; os.makedirs(DATA, exist_ok=True); tab = []
    for i, k in enumerate(keys):
        ms = sorted({m for t in TAGS for (kk, m) in F[t] if kk == k})
        a('\n## ' + lab(k))
        a('%7s | %-24s | %-24s | %-24s' % ('n', 'old: its rho W oc', 'galerkin: its rho W oc', 'none: its rho W oc'))
        with open(os.path.join(DATA, 'scalgal_%d.dat' % i), 'w') as fh:
            fh.write('n ' + ' '.join('%s_%s' % (q, t) for t in TAGS for q in ('wk', 'rho', 'its', 'W', 'oc')) + '\n')
            for m in ms:
                row, cells = [], []
                for t in TAGS:
                    s = F[t].get((k, m))
                    if s is None: row += ['nan'] * 5; cells.append('%-24s' % '--'); continue
                    wk = work(s); row += ['%.4e' % wk if np.isfinite(wk) else 'nan', '%.4e' % s['rho'], str(s['its'] or 'nan'), '%.3f' % s['W'], '%.3f' % s['oc']]
                    cells.append('%4s %6.3f %5.1f %4.2f    ' % (s['its'] if s['its'] else 'div', min(s['rho'], 99), s['W'], s['oc']))
                fh.write('%d ' % (m * m) + ' '.join(row) + '\n'); a('%7d | ' % (m * m) + ' | '.join(cells))
        ex = {}
        for t in TAGS:
            mm = [m for m in ms if (k, m) in F[t]]
            ex[t] = fit([m * m for m in mm], [work(F[t][(k, m)]) for m in mm]) if len(mm) == len(ms) else np.nan
        a('  exponent of work per unknown to 1e-8:  ' + '  '.join('%s %s' % (t, '%.2f' % ex[t] if np.isfinite(ex[t]) else 'div/--') for t in TAGS))
        mx = ms[-1]; last = {t: F[t].get((k, mx)) for t in TAGS}
        tab.append((k, mx, last, ex))
    open(os.path.join(HERE, 'results_ml_scaling_gal_summary.txt'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    write_tab(tab); write_fig()


def cell(s):
    if s is None: return '--', '--', '--'
    r = s['rho']
    return (r'$\ge1$' if r >= 1 else '%.3f' % r), (str(s['its']) if s['its'] else 'div'), ('%.0f' % work(s) if s['its'] else '--')


def write_tab(tab):
    T = [r'\begin{tabular}{@{}l rrr rrr rrr rrr@{}}\toprule',
         r' & \multicolumn{3}{c}{$\rho$ at $n=256^2$} & \multicolumn{3}{c}{cycles to $10^{-8}$} & \multicolumn{3}{c}{work to $10^{-8}$}'
         r' & \multicolumn{3}{c}{exponent of work}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(l){11-13}',
         r'pair & old & Gal. & none & old & Gal. & none & old & Gal. & none & old & Gal. & none\\\midrule']
    for k, mx, last, ex in tab:
        c = [cell(last[t]) for t in TAGS]
        T.append(lab(k, True) + ' & ' + ' & '.join(x[0] for x in c) + ' & ' + ' & '.join(x[1] for x in c) + ' & '
                 + ' & '.join(x[2] for x in c) + ' & ' + ' & '.join('%.2f' % ex[t] if np.isfinite(ex[t]) else '--' for t in TAGS) + r'\\')
    T.append(r'\bottomrule\end{tabular}')
    open(os.path.join(DATA, 'scalgal_tab.tex'), 'w').write('\n'.join(T) + '\n')


def write_fig():
    L = []; a = L.append; nc = 5; nr = -(-len(keys) // nc)
    a('% generated by rbamg/ml_scaling_gal_summary.py')
    a(r'\providecolor{cBlue}{HTML}{257DE0}\providecolor{cOrange}{HTML}{F47230}\providecolor{cGray}{HTML}{8C8C8C}')
    a(r'\begin{tikzpicture}')
    a(r'\begin{groupplot}[group style={group size=%d by %d,horizontal sep=0.9cm,vertical sep=1.25cm},width=4.1cm,height=3.4cm,' % (nc, nr))
    a(r'  xmode=log,ymode=log,xmin=600,xmax=1.1e5,xtick={1e3,1e4,1e5},ymin=10,ymax=4000,tick label style={font=\tiny},')
    a(r'  title style={font=\scriptsize,yshift=-3pt},grid=major,major grid style={draw=black!8},axis line style={draw=black!55},')
    a(r'  every axis plot/.append style={line width=0.8pt,mark size=1.4pt}]')
    for i, k in enumerate(keys):
        r_, c_ = divmod(i, nc)
        opt = ['title={%s}' % lab(k, True)]
        if c_ == 0: opt.append(r'ylabel={\scriptsize work to $10^{-8}$}')
        if r_ == nr - 1 or i + nc >= len(keys): opt.append(r'xlabel={\scriptsize $n$}')
        if i == 0: opt.append(r'legend to name=scalgal,legend columns=3,legend style={font=\scriptsize,draw=none,/tikz/every even column/.append style={column sep=10pt}}')
        a(r'\nextgroupplot[%s]' % ','.join(opt))
        for t, sty, nm in (('old', 'cOrange,mark=triangle*', 'current filter'), ('galerkin', 'cBlue,mark=square*', 'Galerkin levels only'),
                           ('none', 'cGray,dashed,mark=o', 'no filter')):
            a(r'  \addplot[%s,unbounded coords=jump] table[x=n,y=wk_%s]{data/scalgal_%d.dat};%s' % (sty, t, i, r' \addlegendentry{%s}' % nm if i == 0 else ''))
    a(r'\end{groupplot}')
    a(r'\end{tikzpicture}\\[2pt]')
    a(r'\pgfplotslegendfromname{scalgal}')
    open(os.path.join(DATA, 'scalgal_fig.tex'), 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
