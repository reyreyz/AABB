"""Summary of why_terms_ex1.py / why_terms_flowed.py -> results_why_terms.md and latex/data/why_*.tex tables."""
import json
e = lambda v: '%.1e' % v if v is not None else '--'
F = [json.loads(l) for l in open('results_why_flowed_tpt_m32.jsonl')]
X = [json.loads(l) for l in open('results_why_ex1_m48.jsonl')]
NAME = {('eps1e+00 th0.00', 'RS'): 'RS Poisson', ('eps1e+00 th0.00', 'PW'): 'PW Poisson', ('recirc eps1e-04', 'RS'): 'RS recirc. 1e-4',
        ('eps1e-04 th0.39', 'RS'): 'RS aniso. 1e-4', ('eps1e-03', 'RSd'): 'RSd heat flux', ('checker c1e+02', 'AIR'): 'AIR checker 1e2',
        ('eps1e-04 th0.39', 'AIR'): 'AIR aniso. 1e-4', ('eps1e-02 th0.39', 'SA'): 'SA aniso. 1e-2', ('lognormal c1e+02', 'UA'): 'UA lognormal',
        ('recirc eps1e+00', 'PW'): 'PW recirc. 1'}
TEXN = {k: v.replace(' 1e-4', r'\ $10^{-4}$').replace(' 1e-2', r'\ $10^{-2}$').replace(' 1e2', r' $10^2$').replace('recirc. 1', r'recirc.\ $1$')
        for k, v in NAME.items()}
L = []


def limiter(r):
    """largest jump along exact -> truncated -> filtered A_c (two levels) -> V-cycle, in rho"""
    fl = 1e-15
    j = {'truncation': r['rhoEtrunc'] / max(r['rhoEexact'], fl), 'coarse filter': r['rhoETG'] / max(r['rhoEtrunc'], fl),
         'coarse levels': r['rhoEV'] / max(r['rhoETG'], fl)}
    k = max(j, key=j.get)
    return (k if j[k] > 1.5 else 'none (still improving)'), j


# ---- flowed: two-level ladders ----
L.append('# Why added expansion terms stop paying\n')
L.append('## Flowed method, two levels (n = 32^2, untruncated): E = D + S\n')
L.append('D = (I-Pi_s) Q K^s What Pbar (omitted terms), S = (I-Pi_s) Q K^k Qbar (CR power).\n')
L.append('| pair | rho(K) | k=2, s=1,2,3,4,8: ||D|| | ||S|| | rho(E) | rho(K)^2 | blocks a=1..4 (flowed R): ||D||/||S|| | rho(E_a) | R0: ||(I-Pi)Q|| | flowed: ||(I-Pi)Q|| |')
L.append('|---|---|---|---|---|---|---|---|---|---|')
for o in F:
    nm = NAME[(o['prob'], o['method'])]
    if 'two' not in o: L.append(f'| {nm} | error |'); continue
    t = lambda lad, R: [r for r in o['two'] if r['ladder'] == lad and r['R'] == R]
    k2 = {r['s']: r for r in t('k2', 'flow')}; bl = t('blocks', 'flow'); bf = t('blocks', 'fix')
    L.append(f"| {nm} | {o['rhoK']:.3f} | " + ' '.join(e(k2[s]['D']) for s in (1, 2, 3, 4, 8)) + ' | ' + ' '.join(e(k2[s]['S']) for s in (1, 2, 3, 4, 8))
             + ' | ' + ' '.join(e(k2[s]['rhoE']) for s in (1, 2, 3, 4, 8)) + f" | {e(o['rhoK'] ** 2)} | "
             + ' '.join('%.2f' % (r['D'] / r['S']) if r['S'] > 1e-200 else '--' for r in bl) + ' | ' + ' '.join(e(r['rhoE']) for r in bl)
             + ' | ' + ' '.join('%.1f' % r['IPiQ'] for r in bf) + ' | ' + ' '.join('%.2f' % r['IPiQ'] for r in bl) + ' |')
L.append('\n## Flowed method, V-cycle (n = 32^2): rho of exact two-level -> truncated -> filtered A_c (= E_TG) -> V-cycle\n')
L.append('| pair | a | rho exact | rho truncated | rho E_TG | rho V | rho level-1 cycle | limiter (largest jump) |')
L.append('|---|---|---|---|---|---|---|---|')
mlrows = []
for o in F:
    nm = NAME[(o['prob'], o['method'])]
    for r in o['ml']:
        if 'err' in r: continue
        lim, j = limiter(r)
        L.append(f"| {nm} | {r['a']} | {e(r['rhoEexact'])} | {e(r['rhoEtrunc'])} | {e(r['rhoETG'])} | {e(r['rhoEV'])} | {e(r.get('rhoEc'))} | {lim} |")
        mlrows.append((o, r, lim))

# ---- Example 1 ----
L.append('\n## Example 1 (injection, F-relaxation, m = 48): E = D + S (unfiltered), filter part, V-cycle\n')
L.append('| problem | nu | d_P | ||D|| | ||S|| | ||K^nu|| | ||(I-Pi)Q|| | filter ||E^f - E|| | ||E_TG|| | coarse ||E_V - E_TG|| | rho(K) | rho(K_1) |')
L.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
for o in X:
    for r in o['rows']:
        L.append(f"| {o['prob']} | {r['nu']} | {r['s']} | {e(r['D'])} | {e(r['S'])} | {e(r['CRpow'])} | {r['IPiQ']:.1f} | {e(r['Ffilt'])} | {e(r['ETG'])} | "
                 f"{e(r['coarse'])} | {o['rhoK']:.3f} | {e(r.get('rhoK1'))} |")
open('results_why_terms.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
