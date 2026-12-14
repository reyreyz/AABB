"""Space-time (F6) and graph (F7) summary for sec_rbamg: two-level (results_tpt_tg_m64.jsonl) and multilevel (results_tpt_stg_m128.jsonl).
Writes latex/data/stg_table.tex: per pair the multilevel cycles and work to 1e-8 (flowed / matched pyamg / pyamg as shipped) and the two-level
factors (flowed / matched).  Non-convergence within the cycle cap is printed as a dash."""
import json, numpy as np
import os; PFX = os.environ.get('RBPFX', 'tpt')   # 'thy': theory rerun, 'pair': exact pairing (RBPAIR=ff)
import os as _os; DATA = _os.environ.get('RBDATA') or ('latex/data_pair' if _os.environ.get('RBPFX') == 'pair' else 'latex/data')   # exact-pairing data kept apart
TG = {(d['fam'], d['prob'], d['method']): d for d in map(json.loads, open('results_' + PFX + '_tg_m64.jsonl')) if d['fam'][:2] in ('F6', 'F7')}
ML = {(d['fam'], d['prob'], d['method']): d for d in map(json.loads, open('results_' + PFX + '_stg_m128.jsonl'))}
NAME = {'adv cfl1': r'advection, CFL 1', 'adv cfl4': r'advection, CFL 4', 'diff cfl1': r'diffusion, CFL 1', 'rgg': 'random geometric', 'delaunay': 'Delaunay'}
ok = lambda r: r.get('its') is not None and r.get('rho', 9) < 1
wu = lambda r: r['W'] * r['its'] if ok(r) else np.inf
f = lambda v: '--' if not np.isfinite(v) else '%.0f' % v
rows, stats = [], {}
for fam in ('F6 spacetime', 'F7 graph'):
    st = stats.setdefault(fam, dict(n=0, wM=0, wE=0, rT=[], rM=[], tgw=0, ncT=0, ncM=0, ncE=0))
    for prob in ([p for p in NAME if p in ('adv cfl1', 'adv cfl4', 'diff cfl1')] if fam[1] == '6' else ['rgg', 'delaunay']):
        for me in ('RS', 'RSd', 'AIR', 'SA', 'UA', 'PW'):
            k = (fam, prob, me); d = ML[k]; t = TG[k]; T, M, E = d['tw'], d['M'], d['E']
            a, b, c = wu(T), wu(M), wu(E); st['n'] += 1; st['wM'] += a < b; st['wE'] += a < c
            st['ncT'] += not ok(T); st['ncM'] += not ok(M); st['ncE'] += not ok(E)
            if np.isfinite(a) and np.isfinite(b): st['rM'].append(b / a)
            st['tgw'] += t['rho_sp'] < t['rhoM']
            rows.append('%s & %s & %s & %s & %s & %s & %.2f & %.2f\\\\' % (NAME[prob] if me == 'RS' else '', me,
                        ('%d' % T['its']) if ok(T) else '--', f(a), f(b), f(c), t['rho_sp'], t['rhoM']))
    rows.append(r'\midrule')
rows = rows[:-1]
hdr = (r'\begin{tabular}{@{}llrrrrrr@{}}\toprule' '\n'
       r' & & \multicolumn{4}{c}{V-cycle, $n=128^2$} & \multicolumn{2}{c}{two-level factor, $n=64^2$}\\\cmidrule(lr){3-6}\cmidrule(lr){7-8}' '\n'
       r'problem & method & cycles & WU & WU matched & WU shipped & flowed & matched\\\midrule')
open(DATA + '/stg_table.tex', 'w').write(hdr + '\n' + '\n'.join(rows) + '\n' + r'\bottomrule\end{tabular}' + '\n')
for fam, st in stats.items():
    r = np.array(st['rM'])
    print(fam, 'pairs', st['n'], 'V work wins vs matched', st['wM'], 'vs shipped', st['wE'], 'nonconv T/M/E', st['ncT'], st['ncM'], st['ncE'],
          'median ratio M/T (both conv) %.2f geo %.2f (%d)' % (np.median(r), np.exp(np.log(r).mean()), len(r)), 'two-level factor wins', st['tgw'])
print(open(DATA + '/stg_table.tex').read())
