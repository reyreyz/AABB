"""LaTeX table for the scaling study: per case, cycles to 1e-8 at n = 32^2..256^2 and operator complexity / work exponent
for the unfiltered twin, coarse filtering tol .005, and (where run) tol .001. Writes latex/figures/ml_scaling_table.tex."""
import json, os, re, numpy as np
CAP = 200; key = lambda o: (o['fam'], o['prob'], o['method'])
def load(f): return {(key(o), o['m']): o for o in map(json.loads, open(f))} if os.path.exists(f) else {}
U, F5, F1 = load('results_ml_scaling.jsonl'), load('results_ml_scaling_filt.jsonl'), load('results_ml_scaling_filt001.jsonl')
keys = []; [keys.append(k) for (k, m) in U if k not in keys]
MS = (32, 64, 128, 256)
def prob(k):
    fam, p, meth = k; f = fam.split(' ', 1)[1]
    if p == 'eps1e+00 th0.00': return meth, 'Poisson'
    p = p.replace('eps', r'$\varepsilon{=}').replace(' th', r'$, $\theta{=}').replace('checker c', r'checker $c{=}').replace('lognormal c', r'lognormal $c{=}')
    p = p.replace('recirc ', 'recirc ') + '$'
    p = re.sub(r'1e-0(\d)', r'10^{-\1}', p); p = re.sub(r'1e\+0(\d)', lambda m_: '1' if m_.group(1) == '0' else '10^{%s}' % m_.group(1), p)
    return meth, ({'aniso': 'aniso.', 'convdiff': 'conv.-diff.', 'jump': 'jump', 'heatflux': 'heat flux'}[f] + ' ' + p).replace('$$', '')
def its(s): return s.get('its') if s.get('its') and s['its'] < CAP else CAP
def conv(s): return bool(s.get('its')) and s['its'] < CAP
def row(D, k):
    S = [D[(k, m)]['tw'] for m in MS if (k, m) in D and 'rho' in D[(k, m)]['tw']]
    if len(S) < len(MS): return None
    c = ['%d' % s['its'] if conv(s) else ('div.' if s['rho'] >= 1 else r'$>$200') for s in S]
    n = np.array(MS, float) ** 2; ex = np.polyfit(np.log(n), np.log([s['W'] * its(s) for s in S]), 1)[0]
    ok = all(conv(s) for s in S)
    return c, '%.2f' % S[-1]['oc'], ('%.2f' % ex) if ok else '--'
L = [r'\begin{tabular}{lll cccc cc}', r'\toprule',
     r' & & & \multicolumn{4}{c}{cycles to $10^{-8}$ at $n=$} & oc & work \\',
     r'\cmidrule(lr){4-7}', r'meth. & problem & filter & $32^2$ & $64^2$ & $128^2$ & $256^2$ & $256^2$ & exp. \\', r'\midrule']
for i, k in enumerate(keys):
    meth, p = prob(k); first = True
    B = {}
    for m in MS:
        o = U.get((k, m))
        if o: b = min((o[q] for q in ('E', 'blk') if 'rho' in o.get(q, {})), key=lambda s: (its(s) * s['W'], s['rho'])); B[(k, m)] = dict(tw=b)
    for lab, D in (('none', U), ('$.005$', F5), ('$.001$', F1), ('ML-$E_\\mathrm{best}$', B)):
        r = row(D, k)
        if r is None: continue
        L.append('%s & %s & %s & %s & %s & %s \\\\' % (meth if first else '', p if first else '', lab, ' & '.join(r[0]), r[1], r[2])); first = False
    L.append(r'\addlinespace[2pt]' if i < len(keys) - 1 else r'\bottomrule')
L.append(r'\end{tabular}')
open('latex/figures/ml_scaling_table.tex', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
