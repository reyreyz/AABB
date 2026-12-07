"""Scaling of the cases where the screen found twins cheaper than the PyAMG base (m = 127, 255, 511 / 3D 24, 40, 64)."""
import sys, json, time, numpy as np, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/user/AABB/rbamg')
from multiprocessing import Pool
from twin_amg import build, solve
from twin_amg_problems import PROBLEMS
from twin_amg_screen import TWINS

CASES = [('Poisson 2D', 'AIR', ['base', 'tw .02/.05', 'P only .02/.05']),
         ('aniso rotated', 'AIR', ['base', 'tw .01/.02', 'tw .05/.1 p4', 'P only .05/.1 p4']),
         ('aniso rotated eps1e-2', 'AIR', ['base', 'tw .02/.05', 'P only .02/.05']),
         ('aniso aligned eps1e-3', 'AIR', ['base', 'tw .1/.2 p3']),
         ('aniso rotated', 'RS', ['base', 'tw .01/.02', 'tw .01/.02 R=Pp', 'P only .02/.05']),
         ('Poisson 3D', 'AIR', ['base', 'P only .02/.05', 'tw .02/.05'])]

def task(t):
    prob, base, m, lab = t
    A = PROBLEMS[prob](m); b = A @ np.random.default_rng(1).standard_normal(A.shape[0])
    try:
        t0 = time.time(); H = build(A, base, TWINS[lab]); ts = time.time() - t0
        r = solve(H, b, maxit=600); r.pop('x')
        return dict(prob=prob, base=base, m=m, n=A.shape[0], v=lab, setup_s=ts, **r)
    except Exception as e:
        return dict(prob=prob, base=base, m=m, n=A.shape[0], v=lab, ok=False, err=repr(e)[:120])

if __name__ == '__main__':
    tasks = [(p, b, m, v) for p, b, vs in CASES for m in ((24, 40, 64) if '3D' in p else (127, 255, 511)) for v in vs]
    tasks.sort(key=lambda t: -t[2])
    import os
    done = set()
    if os.path.exists(sys.argv[1]):
        for line in open(sys.argv[1]):
            r = json.loads(line); done.add((r['prob'], r['base'], r['m'], r['v']))
    tasks = [t for t in tasks if t not in done]
    with Pool(4) as p, open(sys.argv[1], 'a') as f:
        for r in p.imap_unordered(task, tasks, chunksize=1):          # one JSON line per finished run (resumable)
            f.write(json.dumps(r, default=float) + '\n'); f.flush()
