"""latex/data/tg_<case>.dat from results_twogrid_tg_scaling.jsonl: two-grid factor and cycles to 1e-8 against n, pyamg (as shipped) and flowed.
cycles: measured, residual reduced by 1e-8 from a zero initial guess (random exact solution); not reached within 1000 cycles -> written as 1000.
work units to 1e-8 = cycles x work per cycle (results_twogrid_tg_work.jsonl, model of twogrid_work_rec_run.py); pyamg not converged: 1000 cycles."""
import json, math
TAG = {('recirc eps1e-04', 'RS'): 'rsrecirc', ('eps1e-06', 'RS'): 'rsheat', ('eps1e-02 th0.39', 'AIR'): 'airaniso',
       ('checker c1e+06', 'SA'): 'sachk', ('eps1e-02 th0.39', 'PW'): 'pwaniso'}
cyc = lambda c: 1000 if c is None else c
rows = {}
W = {(d['prob'], d['method'], d['m']): d for d in map(json.loads, open('results_twogrid_tg_work.jsonl'))}
for d in map(json.loads, open('results_twogrid_tg_scaling.jsonl')):
    if 'rho_sp' in d: rows.setdefault(TAG[(d['prob'], d['method'])], {})[d['m']] = d   # last entry per size wins
for t, g in rows.items():
    with open('latex/data/tg_%s.dat' % t, 'w') as f:
        f.write('n rhoB rhoF cycB cycF wuB wuF\n')
        for m in sorted(g):
            d = g[m]; w = W[(d['prob'], d['method'], m)]; f.write('%d %.6g %.6g %d %d %.1f %.1f\n' % (m * m, d['rhoE'], d['rho_sp'], cyc(d['cycE']), cyc(d['cycF']), cyc(d['cycE']) * w['WE'], cyc(d['cycF']) * w['WT']))
    print(t, open('latex/data/tg_%s.dat' % t).read())
