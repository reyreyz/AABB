"""Animation: coupled flow Psi = Phi - lam F(G Y) (volflow.tex Sec. 6), RB-GS Poisson 31 x 31, n_c = 225, random start.
Each frame: soft chart Y (point size ~ max_j y_cj), vertex chart C = argmax_c y_cj, ||E||_A of P = G E_C.  Output anim/coupled_flow.gif"""
import json, sys, os
import numpy as np
import jax, jax.numpy as jnp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
jax.config.update("jax_enable_x64", True)
src = open("coupled_flow.py").read()
exec(src[:src.index("\nout = {}")])                                    # problem, setup, metrics
BLUE, ORANGE, GREEN, INK, INK2, GRID = "#257de0", "#f47230", "#008a17", "#191919", "#666666", "#c2c2c2"

A, M, T, G = problem(1.0, "rbgs")
F, Ah, Aih = setup(A, T, I)
TA = Ah @ T @ Aih
def EA(C):                                                             # ||(1 - Pi) T||_A,  P = G E_C
    Q = np.linalg.qr(Ah @ G[:, C])[0]
    return float(np.linalg.norm(TA - Q @ (Q.T @ TA), 2))

def flow(lam, steps=1000, eta=0.15, every=10, seed=0):
    Gj = jnp.asarray(G); K = Gj.T @ Gj
    gF = jax.jit(jax.value_and_grad(lambda Y: F(Gj @ Y, (Gj @ Y).T)))
    @jax.jit
    def step(Y, h):
        S = Y.T @ K @ Y
        d = K @ Y @ jnp.linalg.inv(S) - lam * h                        # fitness: dPhi/dY - lam dF/dY
        r = d - jnp.sum(Y * d, 0)                                      # replicator
        Y = Y * jnp.exp(eta * r / (jnp.abs(r).max(0) + 1e-300))        # exponentiated gradient
        return Y / Y.sum(0), 0.5 * jnp.linalg.slogdet(S)[1]
    Y = jnp.asarray(np.random.default_rng(seed).dirichlet(np.ones(n), 225).T)
    snaps = []
    for t in range(steps + 1):
        Fv, h = gF(Y)
        if t % every == 0:
            Yn = np.asarray(Y); C = np.unique(Yn.argmax(0))
            snaps.append(dict(t=t, w=Yn.max(1), C=C, E=EA(C), F=float(Fv), minmax=float(Yn.max(0).min())))
            print(lam, t, len(C), round(snaps[-1]["E"], 4), round(snaps[-1]["minmax"], 3), flush=True)
        Y, phi = step(Y, h)
    return snaps

S10, S0 = flow(10.0), flow(0.0)
json.dump({f"lam={l}": [{k: (v.tolist() if k == "C" else v) for k, v in s.items() if k != "w"} for s in S]
           for l, S in ((10, S10), (0, S0))}, open("results/coupled_flow_anim.json", "w"), indent=1)
E_full = EA(full)

fig = plt.figure(figsize=(9.6, 4.0), dpi=100)
ax1 = fig.add_axes([0.02, 0.1, 0.42, 0.78]); ax2 = fig.add_axes([0.55, 0.2, 0.42, 0.66])
ax1.set_xlim(-1, N); ax1.set_ylim(-1, N); ax1.set_aspect("equal"); ax1.set_xticks([]); ax1.set_yticks([])
[s.set_color(GRID) for s in ax1.spines.values()]
ax1.scatter(ij[full, 0], ij[full, 1], s=26, facecolor="none", edgecolor=GRID, lw=0.7)
soft = ax1.scatter(ij[:, 0], ij[:, 1], s=0 * ij[:, 0], color=BLUE, alpha=0.35, lw=0)
hard = ax1.scatter([], [], s=12, color=BLUE)
off = ax1.scatter([], [], s=12, color=ORANGE)
ttl = ax1.set_title("", fontsize=9, color=INK)
ts = [s["t"] for s in S10]
ax2.plot(ts, [s["E"] for s in S0], color=INK2, lw=1, label=r"$\lambda=0$ (volume only)")
ax2.axhline(E_full, color=GREEN, lw=0.9, ls="--"); ax2.text(ts[-1], E_full + 0.006, "full coarsening", ha="right", fontsize=7, color=GREEN)
ln, = ax2.plot([], [], color=BLUE, lw=1.6, label=r"$\lambda=10$ (volume + convergence)")
dot, = ax2.plot([], [], "o", color=BLUE, ms=4)
ax2.set_xlim(0, ts[-1]); ax2.set_ylim(0.45, 1.0)
ax2.set_xlabel("flow step", fontsize=8); ax2.set_title(r"$\|E\|_A$ of vertex chart $P=GE_C$", fontsize=9, color=INK)
ax2.legend(fontsize=7, frameon=False, loc="upper right"); ax2.tick_params(labelsize=7); [s.set_color(GRID) for s in ax2.spines.values()]
foot = fig.text(0.5, 0.02, "", ha="center", fontsize=8.5, color=INK)

frames = list(range(len(S10))) + [len(S10) - 1] * 20
def draw(k):
    s = S10[k]
    soft.set_sizes(60 * s["w"] ** 2)
    on, of = np.intersect1d(s["C"], full), np.setdiff1d(s["C"], full)
    hard.set_offsets(ij[on] if len(on) else np.empty((0, 2))); off.set_offsets(ij[of] if len(of) else np.empty((0, 2)))
    ttl.set_text(f"step {s['t']}: {len(s['C'])} distinct C points, {len(on)} on full-coarsening lattice")
    ln.set_data(ts[:k + 1], [x["E"] for x in S10[:k + 1]]); dot.set_data([s["t"]], [s["E"]])
    foot.set_text(f"replicator flow on Y:  fitness = dPhi/dY - lam dF/dY,   min_j max_c y_cj = {s['minmax']:.2f},   ||E||_A = {s['E']:.3f}")
    return []

os.makedirs("anim", exist_ok=True)
FuncAnimation(fig, draw, frames=frames, interval=80).save("anim/coupled_flow.gif", writer=PillowWriter(fps=12))
draw(len(S10) - 1); fig.savefig("anim/coupled_flow_final.png", dpi=110)
