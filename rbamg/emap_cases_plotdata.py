"""results_emap_cases.jsonl -> latex/pgfplots/data/ec_*.dat (scaling) and eh_*.dat (residual vs work)."""
import json, collections
D = 'latex/pgfplots/data/'
rows = [json.loads(l) for l in open('results_emap_cases.jsonl')]
HM = {'heatflux_air': 256, 'aniso_air': 128, 'aniso_rs': 256, 'stag_rs': 256}   # history size (aniso_air: both diverge at 256)
for case in HM:
    for v in ('E', 'twin'):
        rs = sorted([r for r in rows if r['case'] == case and r['v'] == v], key=lambda r: r['n'])
        ok = [r for r in rs if r['ok']]; bad = [r for r in rs if not r['ok']]
        with open(D + 'ec_%s_%s.dat' % (case, v), 'w') as f:      # converged runs: n, total WU to 1e-8, cycles
            f.write('n WU cyc\n' + ''.join('%d %.1f %d\n' % (r['n'], r['wu'], r['cyc']) for r in ok))
        with open(D + 'ec_%s_%s_bad.dat' % (case, v), 'w') as f:  # failed runs: WU spent when stopped (cap or divergence)
            f.write('n WU cyc\n' + ''.join('%d %.1f %d\n' % (r['n'], r['wu'], r['cyc']) for r in bad))
        h = [r for r in rs if r['m'] == HM[case]][0]
        with open(D + 'eh_%s_%s.dat' % (case, v), 'w') as f:      # W = cumulative WU, R = ||r_k||/||r_0||
            f.write('W R\n' + ''.join('%.2f %.4e\n' % (w, x) for w, x in zip(h['wus'], h['res']) if x < 1e4))
