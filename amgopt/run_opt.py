"""Optimise ||E^k|| of a multilevel cycle, matrix-free.

  python run_opt.py --N 63 --L 4 --cycle V --k 12 --norm 2 --iters 600
  --norm 2    : smoothed 2-norm, max over tracked block V (r vectors), Schatten-p with large p
  --norm fro  : unbiased deflated-Hutchinson Frobenius  (p=2)
  --norm s4   : unbiased Schatten-4                     (p=4)
"""
import argparse, time
import numpy as np
import jax
import jax.numpy as jnp
from core import Hierarchy, make_E
from objective import optimise, sigma_max

ap = argparse.ArgumentParser()
ap.add_argument("--N", type=int, default=63); ap.add_argument("--L", type=int, default=4)
ap.add_argument("--cycle", default="V"); ap.add_argument("--nu", type=int, nargs=2, default=[1, 1])
ap.add_argument("--k", type=int, default=12); ap.add_argument("--norm", default="2")
ap.add_argument("--p", type=float, default=32.0); ap.add_argument("--r", type=int, default=16)
ap.add_argument("--probes", type=int, default=8); ap.add_argument("--iters", type=int, default=600)
ap.add_argument("--lr", type=float, default=3e-3); ap.add_argument("--tieR", action="store_true")
ap.add_argument("--eps", type=float, default=1.0); ap.add_argument("--dense_check", action="store_true")
a = ap.parse_args()

H = Hierarchy(a.N, a.L, eps=a.eps, tie_R=a.tieR)
X, XT = make_E(H, a.cycle, tuple(a.nu), k=a.k)
npar = sum(v.size for v in jax.tree_util.tree_leaves(H.theta0))
print(f"n={H.n}  levels={a.L}  cycle={a.cycle}{tuple(a.nu)}  k={a.k}  #params={npar}")

if a.norm == "2":
    p, probes = a.p, 0
elif a.norm == "fro":
    p, probes = 2.0, a.probes
else:
    p, probes = float(a.norm[1:]), a.probes


def report(tag, th):
    s, _ = sigma_max(X, XT, th, H.n, iters=80, r=8)
    out = f"{tag}: ||E^k||_2 = {s[0]:.4e}   ||E^k||_2^(1/k) = {s[0] ** (1 / a.k):.4f}"
    if a.dense_check:
        Ed = np.asarray(make_E(H, a.cycle, tuple(a.nu), k=1)[0](th, jnp.eye(H.n)))
        sv = np.linalg.svd(np.linalg.matrix_power(Ed, a.k), compute_uv=False)
        rho = np.abs(np.linalg.eigvals(Ed)).max()
        out += (f"\n      dense: ||E^k||_2 = {sv[0]:.4e}  ||E^k||_F = {np.sqrt((sv**2).sum()):.4e}"
                f"  ||E^k||_S4 = {((sv**4).sum())**0.25:.4e}  rho(E) = {rho:.4f}  ||E||_2 = "
                f"{np.linalg.svd(Ed, compute_uv=False)[0]:.4f}")
    print(out, flush=True)
    return s


report("initial (bilinear P, R=P^T, RB-GS/Jacobi)", H.theta0)
t0 = time.time()
th, V, hist = optimise(X, XT, H.theta0, H.n, r=a.r, p=p, n_probe=probes, iters=a.iters, lr=a.lr,
                       callback=lambda it, th, v, s: print(f"  it {it:5d}  f={v: .4f}  "
                                                           f"sigma_ritz[0]={s[0]:.3e}  t={time.time()-t0:.1f}s",
                                                           flush=True))
T = time.time() - t0
print(f"time {T:.1f}s  ({T / a.iters * 1e3:.1f} ms/step)")
report("optimised", th)
np.savez(f"theta_N{a.N}_L{a.L}_{a.cycle}_k{a.k}_{a.norm}.npz",
         **{f"{key}{l}": np.asarray(v) for key, vs in th.items() for l, v in enumerate(vs)})
