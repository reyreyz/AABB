"""Full animation of the coupled flow (lam = 10, RB-GS Poisson 31 x 31, n_c = 225, random start) with the
nearest-neighbour energy-minimising interpolation (nn_interp.py) drawn on each frame's chart.  Output anim/coupled_flow_nn.gif"""
import json, os
import numpy as np
from matplotlib.collections import LineCollection
src = open("coupled_flow_anim.py").read()
exec(src[:src.index("S10, S0 = flow")])                                # problem, F, EA, flow
from nn_interp import nn_interp
PURPLE = "#6a4ce2"

def EP(P):                                                             # ||(1 - Pi) T||_A for given P
    Q = np.linalg.qr(Ah @ P)[0]
    return float(np.linalg.norm(TA - Q @ (Q.T @ TA), 2))

S10 = flow(10.0)
S0 = json.load(open("results/coupled_flow_anim.json"))["lam=0"]
for S in (S10, S0):
    for s in S:
        P, s["orph"] = nn_interp(A, ij, np.asarray(s["C"]))
        s["E_nn"] = EP(P)
        if S is S10: s["P"] = P
Pf, _ = nn_interp(A, ij, full); Ef_nn, Ef = EP(Pf), EA(full)
json.dump({"full": {"E_GEC": Ef, "E_nn": Ef_nn},
           "lam=10": [{"t": s["t"], "C": np.asarray(s["C"]).tolist(), "E_GEC": s["E"], "E_nn": s["E_nn"], "orphans": s["orph"]} for s in S10],
           "lam=0": [{"t": s["t"], "E_GEC": s["E"], "E_nn": s["E_nn"], "orphans": s["orph"]} for s in S0]},
          open("results/coupled_flow_anim_nn.json", "w"), indent=1)

fig = plt.figure(figsize=(10.4, 4.6), dpi=100)
ax1 = fig.add_axes([0.01, 0.1, 0.44, 0.8]); ax2 = fig.add_axes([0.54, 0.2, 0.43, 0.68])
ax1.set_xlim(-1, N); ax1.set_ylim(-1, N); ax1.set_aspect("equal"); ax1.set_xticks([]); ax1.set_yticks([])
[s.set_color(GRID) for s in ax1.spines.values()]
ax1.scatter(ij[full, 0], ij[full, 1], s=30, facecolor="none", edgecolor=GRID, lw=0.7)
edges = LineCollection([], colors=PURPLE, alpha=0.5); ax1.add_collection(edges)
soft = ax1.scatter(ij[:, 0], ij[:, 1], s=0 * ij[:, 0], color=BLUE, alpha=0.25, lw=0)
hard = ax1.scatter([], [], s=14, color=BLUE, zorder=3); off = ax1.scatter([], [], s=14, color=ORANGE, zorder=3)
orph = ax1.scatter([], [], s=30, marker="x", color=INK, lw=1.3, zorder=4)
ttl = ax1.set_title("", fontsize=9, color=INK)
ts = [s["t"] for s in S10]
ax2.plot(ts, [s["E"] for s in S0], color=GRID, lw=1, label=r"$\lambda=0$, $P=GE_C$")
ax2.plot(ts, [s["E_nn"] for s in S0], color=GRID, lw=1, ls=":", label=r"$\lambda=0$, NN interp.")
ax2.axhline(Ef, color=BLUE, lw=0.8, ls="--"); ax2.axhline(Ef_nn, color=PURPLE, lw=0.8, ls="--")
ax2.text(ts[-1], Ef - 0.025, "full coarsening, $GE_C$", ha="right", fontsize=7, color=BLUE)
ax2.text(ts[-1], Ef_nn - 0.025, "full coarsening, NN interp.", ha="right", fontsize=7, color=PURPLE)
l1, = ax2.plot([], [], color=BLUE, lw=1.6, label=r"$\lambda=10$, $P=GE_C$")
l2, = ax2.plot([], [], color=PURPLE, lw=1.6, label=r"$\lambda=10$, NN interp.")
d1, = ax2.plot([], [], "o", color=BLUE, ms=4); d2, = ax2.plot([], [], "o", color=PURPLE, ms=4)
ax2.set_xlim(0, ts[-1]); ax2.set_ylim(0.4, 1.02); ax2.set_xlabel("flow step", fontsize=8)
ax2.set_title(r"two-grid $\|E\|_A$ on the current chart", fontsize=9, color=INK)
ax2.legend(fontsize=7, frameon=False, loc="upper right", ncol=2); ax2.tick_params(labelsize=7); [s.set_color(GRID) for s in ax2.spines.values()]
foot = fig.text(0.5, 0.02, "", ha="center", fontsize=8.5, color=INK)

frames = list(range(len(S10))) + [len(S10) - 1] * 24
def draw(k):
    s = S10[k]; C = np.asarray(s["C"]); P = s["P"]
    r, c = np.nonzero(P); keep = ~np.isin(r, C)
    edges.set_segments([[ij[i], ij[C[j]]] for i, j in zip(r[keep], c[keep])])
    edges.set_linewidths(2.2 * np.clip(np.abs(P[r[keep], c[keep]]), 0, 1))
    soft.set_sizes(70 * s["w"] ** 2)
    on, of = np.intersect1d(C, full), np.setdiff1d(C, full)
    hard.set_offsets(ij[on] if len(on) else np.empty((0, 2))); off.set_offsets(ij[of] if len(of) else np.empty((0, 2)))
    isC = np.zeros(n, bool); isC[C] = True; o = np.flatnonzero(~isC & (np.abs(P).sum(1) == 0))
    orph.set_offsets(ij[o] if len(o) else np.empty((0, 2)))
    ttl.set_text(f"step {s['t']}:  {len(C)} C points, {len(on)} on lattice, {len(o)} F points without C neighbour")
    l1.set_data(ts[:k + 1], [x["E"] for x in S10[:k + 1]]); d1.set_data([s["t"]], [s["E"]])
    l2.set_data(ts[:k + 1], [x["E_nn"] for x in S10[:k + 1]]); d2.set_data([s["t"]], [s["E_nn"]])
    foot.set_text(f"blue/orange: C on/off full-coarsening lattice;  purple: NN interpolation weights;  x: orphan F point.   "
                  f"||E||_A:  GE_C {s['E']:.3f},  NN {s['E_nn']:.3f}")
    return []

FuncAnimation(fig, draw, frames=frames, interval=80).save("anim/coupled_flow_nn.gif", writer=PillowWriter(fps=12))
draw(0); fig.savefig("anim/coupled_flow_nn_start.png", dpi=110)
draw(len(S10) - 1); fig.savefig("anim/coupled_flow_nn_final.png", dpi=110)
print("full", Ef, Ef_nn, "final", S10[-1]["E"], S10[-1]["E_nn"], S10[-1]["orph"])
