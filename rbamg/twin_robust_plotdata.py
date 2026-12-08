"""results_twin_robust_scaling.jsonl -> latex/pgfplots/data/rb_*.dat
   rb_<tag>_<variant>.dat   n WU cyc oc fac           (nan = not converged)
   rb_<tag>_pybest.dat      n WU cyc oc  which         best PyAMG default (RS / SA / AIR) at each n
   rb_<tag>_<variant>_cap.dat / _div.dat   n y        marker band for the 600-cycle cap / divergence / setup refused
   rb_ratio_<tag>.dat       n twin_py twin_k0          WU(twin)/WU(PyAMG best), WU(twin)/WU(k0)"""
import sys, json, math
TAG = {'Poisson 2D': 'pois2', 'Poisson 3D': 'pois3', 'jump 1e-6': 'jump', 'lognormal s=2': 'logn', 'jump 3D 1e-4': 'jump3',
       'aniso 5pt 1e-3': 'aniso', 'rotated aniso FE': 'rot', 'Poisson FE 9pt': 'fe9', 'stagnation': 'stag', 'curved': 'curv',
       'counterflow': 'cflow', 'recirculating': 'recirc', 'boundary layer': 'blayer',
       'centred recirc Pe0.9': 'crec', 'centred const Pe4': 'cpe4'}
CAP = 600
NS = ('stag', 'curv', 'cflow', 'recirc', 'blayer', 'crec', 'cpe4')
FIXED = lambda tag: 'lump.1' if tag in NS else 'twin'     # fixed twin: SPD Galerkin k1 pmax6; non-normal PG k1 lump 0.1
VS = ['twin', 'k0', 'lump.05', 'lump.1', 'lump.2', 'drop.1', 'none k1', 'pattern2', 'inj twin', 'inj k0', 'smoother twin', 'PyAMG RS', 'PyAMG SA', 'PyAMG AIR']
VT = {v: v.replace('PyAMG ', '').replace('.', '').replace(' ', '') for v in VS}
R = [json.loads(l) for l in open(sys.argv[1])]
out = sys.argv[2] if len(sys.argv) > 2 else 'latex/pgfplots/data/'
SM = sys.argv[3] if len(sys.argv) > 3 else 'results_twin_smoother_screen.jsonl'   # smoother twins (RS base, beyond F-relaxation)
import os
if os.path.exists(SM):
    for l in open(SM):
        r = json.loads(l)
        if r['v'] == 'RS twin .02/.05 R=Pp': r['v'] = 'smoother twin'; R.append(r)
nan = float('nan')
for prob, tag in TAG.items():
    rows = [r for r in R if r['prob'] == prob]
    if not rows: continue
    okw = [r['wu'] for r in rows if r.get('ok') and r['v'] in ('twin', 'k0', 'inj twin', 'smoother twin', FIXED(tag))]   # plotted curves only
    for n_ in set(r['n'] for r in rows):                                                                                 # + best PyAMG per n
        py_ = [r['wu'] for r in rows if r['n'] == n_ and r['v'].startswith('PyAMG') and r.get('ok')]
        if py_: okw.append(min(py_))
    top = 1.12 * max(okw) if okw else 1.0
    ns = sorted(set(r['n'] for r in rows))
    for j, v in enumerate(VS):
        rr = sorted([r for r in rows if r['v'] == v], key=lambda r: r['n'])
        if not rr: continue
        with open(out + 'rb_%s_%s.dat' % (tag, VT[v]), 'w') as f, open(out + 'rb_%s_%s_cap.dat' % (tag, VT[v]), 'w') as fc, \
             open(out + 'rb_%s_%s_div.dat' % (tag, VT[v]), 'w') as fd:
            f.write('n WU cyc oc fac\n'); fc.write('n y\n'); fd.write('n y\n')
            for r in rr:
                ok = r.get('ok', False)
                f.write('%d %s %s %s %.4f\n' % (r['n'], ('%.2f' % r['wu']) if ok else 'nan', r['cyc'] if ok else 'nan',
                        ('%.3f' % r['oc']) if 'oc' in r else 'nan', min(r.get('fac', nan), 99)))
                if not ok: (fc if r.get('cyc') == CAP else fd).write('%d %.2f\n' % (r['n'], top * (1 + 0.06 * (j % 4))))
    with open(out + 'rb_%s_pybest.dat' % tag, 'w') as f, open(out + 'rb_ratio_%s.dat' % tag, 'w') as g:
        f.write('n WU cyc oc which\n'); g.write('n twin_py twin_k0\n')
        for n in ns:
            py = [r for r in rows if r['n'] == n and r['v'].startswith('PyAMG') and r.get('ok')]
            b = min(py, key=lambda r: r['wu']) if py else None
            f.write('%d %s %s %s %s\n' % (n, '%.2f' % b['wu'] if b else 'nan', b['cyc'] if b else 'nan', '%.3f' % b['oc'] if b else 'nan',
                                          b['v'].split()[1] if b else 'none'))
            tw = [r for r in rows if r['n'] == n and r['v'] == FIXED(tag) and r.get('ok')]
            k0 = [r for r in rows if r['n'] == n and r['v'] == 'k0' and r.get('ok')]
            g.write('%d %s %s\n' % (n, '%.4f' % (tw[0]['wu'] / b['wu']) if tw and b else 'nan',
                                    '%.4f' % (tw[0]['wu'] / k0[0]['wu']) if tw and k0 else 'nan'))
    summ = []
    for v in VS:
        rr = sorted([r for r in rows if r['v'] == v], key=lambda r: r['n'])
        if rr: summ.append('%s: ' % v + ' '.join(('%.0f' % r['wu']) if r.get('ok') else ('cap' if r.get('cyc') == CAP else 'X') for r in rr))
    print('%-6s' % tag, ' | '.join(summ))
