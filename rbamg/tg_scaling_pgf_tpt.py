"""latex/data/tg_<case>.dat from results_tpt_tg_scaling.jsonl (tg_tpt.py, T' C T): two-grid factor, cycles and work to 1e-8 against n.
B = matched pyamg two-grid (pyamg's own P, R, coarse operator, T before and after; AIR: pyamg default), F = ours (truncated flowed transfers,
T' C T).  cycles: residual reduced by 1e-8 from x0 = 0; not reached within 1000 cycles -> 1000.  WU = cycles x work per cycle (W of tg_tpt)."""
import json
import os; PFX = os.environ.get('RBPFX', 'tpt')   # 'thy': theory rerun, 'pair': exact pairing (RBPAIR=ff)
import os as _os; DATA = _os.environ.get('RBDATA') or ('latex/data_pair' if _os.environ.get('RBPFX') == 'pair' else 'latex/data')   # exact-pairing data kept apart
TAG = {('recirc eps1e-04', 'RS'): 'rsrecirc', ('eps1e-06', 'RS'): 'rsheat', ('eps1e-02 th0.39', 'AIR'): 'airaniso',
       ('checker c1e+06', 'SA'): 'sachk', ('eps1e-02 th0.39', 'PW'): 'pwaniso'}
cyc = lambda c: 1000 if c is None else c
rows = {}
for d in map(json.loads, open('results_' + PFX + '_tg_scaling.jsonl')): rows.setdefault(TAG[(d['prob'], d['method'])], {})[d['m']] = d
for t, g in rows.items():
    with open(DATA + '/tg_%s.dat' % t, 'w') as f:
        f.write('n rhoB rhoF cycB cycF wuB wuF\n')
        for m in sorted(g):
            d = g[m]; f.write('%d %.6g %.6g %d %d %.1f %.1f\n' % (m * m, d['rhoM'], d['rho_sp'], cyc(d['cycM']), cyc(d['cyc_sp']), cyc(d['cycM']) * d['WM'], cyc(d['cyc_sp']) * d['W_sp']))
    print(t, open(DATA + '/tg_%s.dat' % t).read())
