"""Summary: c_12 vs eps, sparse study + dense (unconstrained P, R) study."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/aniso_twogrid_n1000.json"))
D = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "aniso_dense.json"))
K = 12
c = lambda rec: np.asarray(rec[0])
rows = []
for cs in S:
    if cs not in D:
        continue
    bc, e = cs.split("_eps")
    best_sp = min(("ours P,R", "ours P,R,M", "ours R=P^T,M"), key=lambda m: c(S[cs][m])[K - 1])
    r = {"case": f"{bc} ε={e}", "bc": bc, "eps": float(e),
         "bilinear": c(S[cs]["bilinear"]), "ideal": c(S[cs]["ideal"]), "opt k=1": c(S[cs]["opt-2"]),
         "best sparse": c(S[cs][best_sp]), "best sparse which": best_sp,
         "dense k=12 (from opt)": c(D[cs]["dense k=12 init=opt"]),
         "dense k=12 (from bilinear)": c(D[cs]["dense k=12 init=bilinear"]),
         "rho dense": D[cs]["dense k=12 init=opt"][1], "rho opt": S[cs]["opt-2"][1]}
    rows.append(r)

cols = ["bilinear", "ideal", "opt k=1", "best sparse", "dense k=12 (from opt)", "dense k=12 (from bilinear)"]
print("| case | " + " | ".join(cols) + " | ρ opt k=1 | ρ dense | ‖E‖₂ dense |")
print("|" + "---|" * (len(cols) + 4))
for r in rows:
    print(f"| {r['case']} | " + " | ".join(f"{r[m][K-1]:.3f}" for m in cols)
          + f" | {r['rho opt']:.3f} | {r['rho dense']:.3f} | {r['dense k=12 (from opt)'][0]:.2f} |")
print("\nbest sparse variant:", {r["case"]: r["best sparse which"] for r in rows})

# ---- figure ------------------------------------------------------------------------
show = ["bilinear", "ideal", "opt k=1", "best sparse", "dense k=12 (from opt)"]
lab = {"bilinear": "bilinear", "ideal": "ideal", "opt k=1": "optimal k=1 (dense)",
       "best sparse": "ours, sparse (best)", "dense k=12 (from opt)": "ours, dense, k=12"}
colr = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]          # validated slots 1-5
ls, mk = ["-", "--", "-", ":", "-"], ["o", "s", "D", "^", "v"]
ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": axis, "axes.labelcolor": ink2,
                     "xtick.color": ink2, "ytick.color": ink2, "axes.linewidth": 0.6})
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.8), sharey=True)
for ax, bc in zip(axs, ["dirichlet", "periodic"]):
    rr = sorted([r for r in rows if r["bc"] == bc], key=lambda r: -r["eps"])
    if not rr:
        continue
    x = [r["eps"] for r in rr]
    for m, c_, l_, k_ in zip(show, colr, ls, mk):
        ax.semilogx(x, [r[m][K - 1] for r in rr], color=c_, ls=l_, marker=k_, ms=3.5, lw=1.4, label=lab[m])
    ax.invert_xaxis(); ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v in x])
    ax.set_xlabel("ε  (anisotropy, stronger →)"); ax.set_title(bc, color=ink, fontsize=8.5)
    ax.axhline(1.0, color=axis, lw=0.7)
    ax.grid(True, color=grid, lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axs[0].set_ylabel(r"$\|E^{12}\|_2^{1/12}$"); axs[0].set_ylim(0, 1.1)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=7, labelcolor=ink2, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig("tex/fig_aniso_summary.pdf"); fig.savefig("tex/fig_aniso_summary.png", dpi=200)
