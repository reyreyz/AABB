"""Staircase of the power ladder: rho(E_N) and ||E_N||_2 vs N for cases without exact cancellation, k = 2 and 3.
Filled markers: N = 1 (mod k), the depths at which the remainder gains k-1 smoothings."""
import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from unified_sweep import problems, smoothers, basis, cfg, configs
from unified_propagator_general_check import formula
m, NMAX = 15, 13
cases = [('rot-aniso', 'PT'), ('convdiff', 'PT'), ('recirc', 'PT'), ('rot-aniso', 'inj'), ('recirc', 'inj')]
C_RHO, C_NRM = '#257de0', '#f47230'
fig, axs = plt.subplots(2, len(cases), figsize=(15, 6.4), sharex=True, constrained_layout=True)
out = {}
for i, k in enumerate((2, 3)):
    for j, (pn, Rm) in enumerate(cases):
        As = problems(m)[pn]; A = As.toarray(); n = A.shape[0]; P, Q, Pb, Qb = basis(As, k)
        M = smoothers(A)['GS']; Mi = np.linalg.inv(M); Ah = Mi @ A; T = np.eye(n) - Ah
        d = dict(n=n, nc=P.shape[1], k=k, A=A, Mi=Mi, Ah=Ah, T=T, P=P, Q=Q, Pb=Pb, Qb=Qb, R=P.T if Rm == 'PT' else Pb)
        rho, nrm = [], []
        for N in range(NMAX + 1):
            c = configs(k)['Markov'][0] if N == 0 else cfg(N, k, lambda q: 'impl', 'drop')
            E = formula(d, c, c, 0)[0]; rho.append(max(abs(np.linalg.eigvals(E)))); nrm.append(np.linalg.norm(E, 2))
        rho, nrm = np.array(rho), np.array(nrm); Ns = np.arange(NMAX + 1); big = (Ns % k == 1)
        out[f'k{k}|{pn}|{Rm}'] = dict(rho=rho.tolist(), norm=nrm.tolist())
        ax = axs[i, j]
        ax.semilogy(Ns, nrm, color=C_NRM, lw=1.5, alpha=.9, label='‖E_N‖₂')
        ax.semilogy(Ns, rho, color=C_RHO, lw=1.5, label='ρ(E_N)')
        ax.semilogy(Ns[big], rho[big], color=C_RHO, lw=0, marker='o', ms=7, label='ρ at N ≡ 1 (mod k)')
        ax.semilogy(Ns[~big], rho[~big], color=C_RHO, lw=0, marker='o', ms=4, mfc='white')
        for N in Ns[big]: ax.axvline(N, color='#dddddd', lw=.8, zorder=0)
        ax.axhline(1, color='#999999', lw=1, ls='--')
        ax.set_title(f"{pn}, R={'Pᵀ' if Rm == 'PT' else 'P̄'}, k={k}", fontsize=10); ax.set_xticks(range(0, NMAX + 1, 2))
        ax.grid(alpha=.2, lw=.5, axis='y')
        if j == 0: ax.set_ylabel('factor')
        if i == 1: ax.set_xlabel('depth N')
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='outside lower center', ncol=3, frameon=False, fontsize=9)
fig.suptitle(f"Power ladder staircase, {m}×{m}, Gauss–Seidel, cases without exact cancellation (vertical lines: N ≡ 1 mod k)", fontsize=11)
fig.savefig('logs_cmp/ladder_staircase.png', dpi=130); fig.savefig('logs_cmp/ladder_staircase.pdf')
json.dump(out, open('logs_cmp/ladder_staircase.json', 'w'))
