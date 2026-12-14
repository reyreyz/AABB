"""Two-level summary for sec_rbamg (T_b C T'_f; AIR C T'_f) against matched pyamg (T_f C T_b; AIR pyamg default).
Groups: 2D F1-F5 (n = 64^2), 3D F8-F9 (n = 16^3), space-time F6 and graph F7 (n = 64^2).
Prints: pairs, wins on the factor (rho_sp < rhoM), medians of rho_sp / rho_id / rhoM / rhoE, losses with factor > 1e-2,
work to 1e-8 (W * cycles; non-convergent = inf) wins and median ratio over the hard pairs (rhoE >= 0.2) and over all pairs."""
import json, numpy as np
inf = np.inf
import os
def L(f): return [d for d in map(json.loads, open(f)) if 'err' not in d and 'errE' not in d] if os.path.exists(f) else []
cy = lambda v: inf if v is None else v
def summ(name, D):
    if not D: print(name, 'no data'); return
    n = len(D); win = sum(d['rho_sp'] < d['rhoM'] for d in D)
    print('\n== %s: %d pairs; factor wins %d; medians sp %.3f id %.3f M %.3f E %.3f' % (name, n, win, *(np.median([d[k] for d in D]) for k in ('rho_sp', 'rho_id', 'rhoM', 'rhoE'))))
    print('   nonconv (1000 cycles): sp %d id %d M %d E %d' % tuple(sum(np.isinf(cy(d[k])) for d in D) for k in ('cyc_sp', 'cyc_id', 'cycM', 'cycE')))
    for d in D:
        if d['rho_sp'] >= d['rhoM'] and d['rho_sp'] > 1e-2:
            print('   loss %-12s %-22s %-4s sp %.3f id %.3f M %.3f' % (d['fam'], d['prob'], d['method'], d['rho_sp'], d['rho_id'], d['rhoM']))
    for lab, S in (('all', D), ('hard', [d for d in D if d['rhoE'] >= 0.2])):
        wf = np.array([d['W_sp'] * cy(d['cyc_sp']) for d in S]); wm = np.array([d['WM'] * cy(d['cycM']) for d in S])
        ok = np.isfinite(wf) & np.isfinite(wm); r = wm[ok] / wf[ok]
        print('   %s: %d pairs, work wins %d (both finite %d, flowed only %d, neither %d); median ratio (both finite) %.2f, geo %.2f; '
              'median cycles sp %.0f M %.0f; median W/cycle sp %.1f M %.1f' % (lab, len(S), int(np.sum(wf < wm)), ok.sum(), int(np.sum(np.isfinite(wf) & ~np.isfinite(wm))),
              int(np.sum(~np.isfinite(wf) & ~np.isfinite(wm))), np.median(r) if len(r) else np.nan, np.exp(np.mean(np.log(r))) if len(r) else np.nan,
              np.median([cy(d['cyc_sp']) for d in S]), np.median([cy(d['cycM']) for d in S]), np.median([d['W_sp'] for d in S]), np.median([d['WM'] for d in S])))
        for d in S:
            if not d['W_sp'] * cy(d['cyc_sp']) < d['WM'] * cy(d['cycM']):
                print('      work loss %-12s %-22s %-4s sp %s cyc x %.1f  M %s cyc x %.1f' % (d['fam'], d['prob'], d['method'], d['cyc_sp'], d['W_sp'], d['cycM'], d['WM']))
    for me in ('RS', 'RSd', 'AIR', 'SA', 'UA', 'PW'):
        S = [d for d in D if d['method'] == me]
        if S: print('   %-4s %2d pairs, median sp %.3f M %.3f, wins %d' % (me, len(S), np.median([d['rho_sp'] for d in S]), np.median([d['rhoM'] for d in S]), sum(d['rho_sp'] < d['rhoM'] for d in S)))

if __name__ == '__main__':
    D2 = L('results_tpt_tg_m64.jsonl'); D3 = L('results_tpt_tg_m16_3d.jsonl')
    summ('2D F1-F5, n=64^2', [d for d in D2 if d['fam'][:2] in ('F1', 'F2', 'F3', 'F4', 'F5')])
    summ('3D F8-F9, n=16^3', D3)
    summ('F6 space-time, n=64^2', [d for d in D2 if d['fam'].startswith('F6')])
    summ('F7 graph, n=64^2', [d for d in D2 if d['fam'].startswith('F7')])
    try:
        S = L('results_tpt_tg_scaling.jsonl')
        print('\n== size study')
        for d in sorted(S, key=lambda d: (d['method'], d['prob'], d['m'])):
            print('   %-4s %-18s m=%3d  rho sp %.4f id %.4f M %.4f E %.4f | cyc sp %s M %s E %s | W sp %.1f M %.1f | work sp %.0f M %.0f' % (
                d['method'], d['prob'], d['m'], d['rho_sp'], d['rho_id'], d['rhoM'], d['rhoE'], d['cyc_sp'], d['cycM'], d['cycE'], d['W_sp'], d['WM'],
                d['W_sp'] * cy(d['cyc_sp']), d['WM'] * cy(d['cycM'])))
    except FileNotFoundError: pass
