"""Figure for tex/volflow.tex: convergence of the flow to vertices, and the charts it reaches for coloured smoothers."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = 31; ij = np.stack(np.unravel_index(np.arange(N * N), (N, N)), 1)
d = json.load(open("results/vol_flow.json"))
INK, INK2, GRID = "#191919", "#666666", "#c2c2c2"
cols = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac"]
lab = {"eps=1, rbgs, nc=225": "RB-GS, $n_c$=225", "eps=1, rbgs, nc=465": "RB-GS, $n_c$=465",
       "eps=1, jacobi, nc=225": "Jacobi, $n_c$=225", "eps=0.01, yline-zebra, nc=465": "zebra, $n_c$=465",
       "eps=0.01, yline-zebra, nc=225": "zebra, $n_c$=225"}
fig = plt.figure(figsize=(7.2, 2.5))
ax = fig.add_axes([0.08, 0.17, 0.34, 0.72])
for c, (k, v) in zip(cols, d.items()):
    t = [h["t"] for h in v["hist"]]; m = [h["min_max_y"] for h in v["hist"]]
    ax.plot(t, m, color=c, lw=1.4, label=lab[k])
ax.set_xlabel("step", fontsize=8); ax.set_title(r"$\min_j\max_i\,y_{ij}$", fontsize=9, color=INK)
ax.tick_params(labelsize=7); ax.legend(fontsize=6.5, frameon=False, loc="lower right")
ax.grid(color="#e7e7e7", lw=0.6); [s.set_color(GRID) for s in ax.spines.values()]
for pos, k, ttl in (([0.47, 0.04, 0.25, 0.78], "eps=1, rbgs, nc=465", "RB-GS, $n_c$=465"),
                    ([0.74, 0.04, 0.25, 0.78], "eps=0.01, yline-zebra, nc=465", r"y-line zebra, $\varepsilon$=0.01")):
    a = fig.add_axes(pos); C = np.array(d[k]["C"])
    a.scatter(ij[C, 0], ij[C, 1], s=2.2, color="#257de0")
    a.set_xlim(-1, N); a.set_ylim(-1, N); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    [s.set_color(GRID) for s in a.spines.values()]
    a.set_title(f"{ttl}\n{len(C)} vertices, all in colour 1, $E=0$", fontsize=7.5, color=INK)
fig.savefig("tex/fig_volflow.pdf"); fig.savefig("tex/fig_volflow.png", dpi=150)
