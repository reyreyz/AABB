"""Tables + figure from aniso_results.json (two-grid anisotropic study)."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1] if len(sys.argv) > 1 else "aniso_results.json"
R = json.load(open(src))
K = 12
cases = list(R)
# the three classical optima coincide for these constant-coefficient problems: merge if so
same = max(np.abs(np.asarray(R[cs][m][0]) - np.asarray(R[cs]["opt-2"][0])).max()
           for cs in cases for m in ("opt-A", "opt-rho"))
print(f"max |c_j(opt-A or opt-rho) - c_j(opt-2)| over all cases = {same:.1e}")
OPT = ["opt-2"] if same < 1e-6 else ["opt-2", "opt-A", "opt-rho"]
METHODS = ["bilinear", "ideal"] + OPT + ["ours P,R", "ours P,R,M", "ours R=P^T,M"]
LABEL = {"bilinear": "bilinear", "ideal": "ideal",
         "opt-2": "optimal k=1 (2=A=ρ)" if len(OPT) == 1 else "opt-2 (k=1)", "opt-A": "opt-A (k=1)",
         "opt-rho": "opt-ρ", "ours P,R": "ours P,R", "ours P,R,M": "ours P,R,M",
         "ours R=P^T,M": "ours R=Pᵀ,M"}


def get(case, m):
    c, rho = R[case][m]
    return np.asarray(c), rho


def table(metric):
    head = "| case | " + " | ".join(LABEL[m] for m in METHODS) + " |"
    rows = [head, "|" + "---|" * (len(METHODS) + 1)]
    for cs in cases:
        vals = []
        for m in METHODS:
            c, rho = get(cs, m)
            v = {"c12": c[K - 1], "rho": rho, "c1": c[0]}[metric]
            vals.append(f"{v:.3f}")
        bc, e = cs.split("_eps")
        rows.append(f"| {bc} ε={e} | " + " | ".join(vals) + " |")
    return "\n".join(rows)


for metric, title in [("c12", f"||E^{K}||_2^(1/{K})"), ("rho", "rho(E)"), ("c1", "||E||_2")]:
    print(f"\n### {title}\n" + table(metric))
print("\n### seed spread of ||E^12||^(1/12) (min, max over seeds)")
for cs in cases:
    print(cs, {m: tuple(round(x, 4) for x in R[cs][m + " spread"]) for m in METHODS if m.startswith("ours")})
print("\n### spectral-optimal diagnostics")
for cs in cases:
    print(cs, {k_: R[cs][k_] for k_ in ("n", "nc", "gap", "condV", "inv_res", "lam_nc1")})

# ---- figure: c_j = ||E^j||^{1/j}, rows = BC, cols = eps --------------------------------
show = METHODS
cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"][:len(show)]  # validated order
ls = (["-", "--", "-", ":", "-", "-."] if len(OPT) == 1 else ["-", "--", "-", "--", "-.", ":", "-", "-."])
mk = (["o", "s", "", "^", "D", "v"] if len(OPT) == 1 else ["o", "s", "", "", "x", "^", "D", "v"])
ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
bcs = ["dirichlet", "periodic"]
epss = sorted({cs.split("_eps")[1] for cs in cases}, key=lambda s: -float(s))
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": axis, "axes.labelcolor": ink2,
                     "xtick.color": ink2, "ytick.color": ink2, "axes.linewidth": 0.6})
fig, axs = plt.subplots(2, len(epss), figsize=(7.0, 3.9), sharex=True, sharey=True, squeeze=False)
YMAX = 2.0
for i, bc in enumerate(bcs):
    for j, e in enumerate(epss):
        ax = axs[i, j]
        cs = f"{bc}_eps{e}"
        if cs not in R:
            ax.set_visible(False); continue
        for m, c_, l_, k_ in zip(show, cols, ls, mk):
            c, _ = get(cs, m)
            jj = np.arange(1, len(c) + 1)
            ax.semilogy(jj, np.minimum(c, YMAX), color=c_, ls=l_, lw=1.2, marker=k_, ms=2.2,
                        markevery=4, label=LABEL[m])
        ax.axvline(K, color=axis, lw=0.7)
        ax.set_title(f"{bc}, ε={e}", color=ink, fontsize=8)
        ax.grid(True, which="both", color=grid, lw=0.4); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if i == 1:
            ax.set_xlabel("j")
        if j == 0:
            ax.set_ylabel(r"$\|E^j\|_2^{1/j}$")
axs[0, 0].set_ylim(0.04, YMAX)
h, lab = axs[0, 0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=len(show), frameon=False, fontsize=6.8, labelcolor=ink2,
           bbox_to_anchor=(0.5, -0.01), handlelength=2.2)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig("tex/fig_aniso.pdf"); fig.savefig("tex/fig_aniso.png", dpi=200)
