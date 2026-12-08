"""strongest E -> E' cases, v2: C/F twins (Jacobi and hybrid F-GS smoother) and pairwise aggregation with root dual.
writes latex/pgfplots/data/e2_<case>_<variant>.dat (converged) and _bad.dat (stopped: cap or divergence)"""
import json
D = 'latex/pgfplots/data/'
src = {}
for fn in ('results_emap_cases_fgs.jsonl', 'results_emap_hybrid.jsonl'):
    for l in open(fn):
        r = json.loads(l); src.setdefault((r['case'], r['v']), []).append(r)
for l in open('results_emap_pwr.jsonl'):
    r = json.loads(l); src.setdefault(('pw_' + r['prob'], r['v']), []).append(r)
PICK = {'heatflux_air': ['E', 'twin J', 'twin JG'], 'aniso_rs': ['E', 'twin J', 'twin JG'], 'stag_rs': ['E', 'twin J', 'twin JG'],
        'heatflux_rs': ['E', 'twin J', 'twin JG'], 'pw_aniso4': ['PW', 'SA', 'PW twin'], 'pw_heatflux': ['PW', 'SA', 'PW twin']}
tag = lambda v: v.replace(' ', '')
for c, vs in PICK.items():
    for v in vs:
        rs = sorted(src[(c, v)], key=lambda r: r['n'])
        ok = [r for r in rs if r['ok']]; bad = [r for r in rs if not r['ok']]
        for suf, rr in (('', ok), ('_bad', bad)):
            with open(D + 'e2_%s_%s%s.dat' % (c, tag(v), suf), 'w') as f:
                f.write('n WU cyc\n' + ''.join('%d %.1f %d\n' % (r['n'], r['wu'], r['cyc'] or 0) for r in rr if r.get('wu')))
        print(c, v, [(r['m'], r['ok'], r['cyc'], round(r.get('wu', 0))) for r in rs])
