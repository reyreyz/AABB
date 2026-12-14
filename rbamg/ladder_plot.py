"""Power ladder (6.11): rho(E_N), ||E_N||_2 and ||E_N^5||_2^(1/5) vs depth N, k=2, 15x15, R = P^T and injection."""
import sys, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from unified_sweep import problems, smoothers, basis, cfg, configs
from unified_propagator_general_check import formula
m, k, NMAX = 15, 2, 12
probs = ['poisson', 'rot-aniso', 'convdiff', 'recirc']
COL = {'rho': '#257de0', 'norm': '#f47230', 'norm5': '#00b894'}
LAB = {'rho': 'ρ(E_N)', 'norm': '‖E_N‖₂', 'norm5': '‖E_N⁵‖₂^(1/5)'}
allimpl = lambda m_: 'impl'
res = {}
for sn in ('GS', 'Jac1.2'):
    fig, axs = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True, constrained_layout=True)
    for j, pn in enumerate(probs):
        As = problems(m)[pn]; A = As.toarray(); n = A.shape[0]; P, Q, Pb, Qb = basis(As, k)
        M = smoothers(A)[sn]; Mi = np.linalg.inv(M); Ah = Mi @ A; T = np.eye(n) - Ah
        for i, Rm in enumerate(('PT', 'inj')):
            d = dict(n=n, nc=P.shape[1], k=k, A=A, Mi=Mi, Ah=Ah, T=T, P=P, Q=Q, Pb=Pb, Qb=Qb, R=P.T if Rm == 'PT' else Pb)
            vals = {'rho': [], 'norm': [], 'norm5': []}
            for N in range(0, NMAX + 1):
                c = configs(k)['Markov'][0] if N == 0 else cfg(N, k, allimpl, 'drop')
                E = formula(d, c, c, 0)[0]
                vals['rho'].append(max(abs(np.linalg.eigvals(E))))
                vals['norm'].append(np.linalg.norm(E, 2))
                vals['norm5'].append(np.linalg.norm(np.linalg.matrix_power(E, 5), 2) ** 0.2)
            res[f'{sn}|{pn}|{Rm}'] = {q: [float(x) for x in v] for q, v in vals.items()}
            ax = axs[i, j]; Ns = np.arange(NMAX + 1)
            for q in ('rho', 'norm', 'norm5'):
                ax.semilogy(Ns, vals[q], color=COL[q], lw=2, marker='o', ms=3.5, label=LAB[q])
            ax.axhline(1, color='#999999', lw=1, ls='--'); ax.axvline(k, color='#bbbbbb', lw=1, ls=':')
            ax.set_xticks(range(0, NMAX + 1, 2)); ax.set_title(f"{pn}, R={'Pᵀ' if Rm == 'PT' else 'P̄'}", fontsize=10); ax.grid(alpha=.25, lw=.5)
            if j == 0: ax.set_ylabel('factor')
            if i == 1: ax.set_xlabel('depth N (powers of Q̄TQ kept)')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"Power ladder (6.11), {m}×{m}, k={k}, smoother {sn}: N=0 Markovian, N=k=2 non-Markovian (dotted line)", fontsize=11)
    fig.savefig(f'logs_cmp/ladder_plot_{sn}.png', dpi=130); fig.savefig(f'logs_cmp/ladder_plot_{sn}.pdf')
json.dump(res, open('logs_cmp/ladder_plot.json', 'w'))
for kk, v in res.items():
    print(f"{kk:28s} rho: " + ' '.join(f'{x:.1e}' for x in v['rho'][::2]) + " | norm: " + ' '.join(f'{x:.2g}' for x in v['norm'][::2]))
