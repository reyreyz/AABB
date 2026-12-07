"""Screen: every problem x PyAMG base x twin configuration; stationary V-cycles, residual 1e-10, exact work units."""
import sys, json, time, numpy as np, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/user/AABB/rbamg')
from multiprocessing import Pool
from twin_amg import build, solve
from twin_amg_problems import PROBLEMS, SPD

TWINS = {
    'base': None,
    'tw .01/.02': dict(droptol=0.01, tau=0.02),
    'tw .02/.05': dict(droptol=0.02, tau=0.05),
    'tw .05/.1 p4': dict(droptol=0.05, tau=0.1, pmax=4),
    'tw .1/.2 p3': dict(droptol=0.1, tau=0.2, pmax=3),
    'tw .01/.02 R=Pp': dict(droptol=0.01, tau=0.02, R='Pp'),
    'P only .02/.05': dict(droptol=0.02, tau=0.05, smoother='base'),
    'P only .05/.1 p4': dict(droptol=0.05, tau=0.1, pmax=4, smoother='base'),
}

def task(t):
    prob, base, m, lab = t
    A = PROBLEMS[prob](m); b = A @ np.random.default_rng(1).standard_normal(A.shape[0])
    try:
        t0 = time.time(); H = build(A, base, TWINS[lab]); ts = time.time() - t0
        r = solve(H, b, maxit=400); r.pop('x'); r.pop('res'); r.pop('wus')
        return dict(prob=prob, base=base, m=m, n=A.shape[0], v=lab, setup_s=ts, **r)
    except Exception as e:
        return dict(prob=prob, base=base, m=m, n=A.shape[0], v=lab, ok=False, err=repr(e)[:120])

if __name__ == '__main__':
    m2, m3, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    tasks = []
    for prob in PROBLEMS:
        m = m3 if '3D' in prob else m2
        for base in (('RS', 'SA', 'AIR') if prob in SPD else ('RS', 'AIR')):
            for lab in TWINS:
                if base == 'AIR' and 'R=Pp' in lab: continue
                tasks.append((prob, base, m, lab))
    with Pool(4) as p:
        res = p.map(task, tasks, chunksize=1)
    json.dump(res, open(out, 'w'), indent=0, default=float)
