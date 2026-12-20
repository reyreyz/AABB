"""Figure for test 14 (grassmann.tex): c12 by method and the C points of the hybrid flow."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("results/joint_cf_flow.json"))
RR = json.load(open("results/riccati_chart.json"))
for e in RR: R[e]["riccati"] = RR[e]
N = 31
epss = ["1", "0.1", "0.01", "0.001"]
ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": axis, "axes.labelcolor": ink2,
                     "xtick.color": ink2, "ytick.color": ink2, "axes.linewidth": 0.6})
series = [("bilinear", "bilinear", "#257de0"), ("std chart, fixed", "standard chart, sparse", "#f47230"),
          ("maxvol chart, fixed", "max-volume chart, sparse", "#00b894"),
          ("joint from std chart", "hybrid from standard chart", "#f2a600"),
          ("joint from maxvol chart", "hybrid from max-volume chart", "#6a4ce2"),
          ("riccati", "hybrid, chart found by the flow", "#008a17"),
          ("Ustar", r"$\mathcal{U}_\star$ (dense)", "#666666")]
fig = plt.figure(figsize=(7.0, 4.6))
ax = fig.add_axes([0.08, 0.56, 0.62, 0.38])
w = 0.115
for s, (key, lab, col) in enumerate(series):
    vals = [R[f"eps{e}"][key]["c12"] for e in epss]
    ax.bar(np.arange(4) + (s - 3) * w, vals, w * 0.92, color=col, label=lab)
ax.set_xticks(range(4)); ax.set_xticklabels([f"ε={e}" for e in epss])
ax.set_ylabel(r"$\|E^{12}\|_2^{1/12}$"); ax.set_ylim(0, 1.05)
ax.grid(True, axis="y", color=grid, lw=0.5); ax.set_axisbelow(True)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=6.6, labelcolor=ink2, loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set_title("(a) mean contraction over 12 cycles, 600 steps per method", fontsize=8, color=ink, loc="left")
for c, e in enumerate(epss):
    a2 = fig.add_axes([0.06 + c * 0.235, 0.05, 0.19, 0.33])
    g = np.zeros(N * N); g[R[f"eps{e}"]["riccati"]["C"]] = 1
    a2.imshow(g.reshape(N, N).T, cmap="Greens", vmin=0, vmax=1.3, origin="lower", interpolation="nearest")
    a2.set_xticks([]); a2.set_yticks([])
    for sp in a2.spines.values(): sp.set_color(axis)
    r = R[f"eps{e}"]["riccati"]
    nr = sum(h[1] for h in r["chart_hist"])
    a2.set_title(f"ε={e}: {nr} + {r['swaps']} exchanges", fontsize=7, color=ink)
fig.text(0.06, 0.43, "(b) C points of the chart found by the flow, from the standard chart;  x horizontal (coupling ε)",
         fontsize=8, color=ink)
fig.savefig("tex/fig_joint.pdf"); fig.savefig("tex/fig_joint.png", dpi=200)
for e in epss:
    print(e, {k: round(R[f"eps{e}"][k]["c12"], 3) for k, _, _ in series})
