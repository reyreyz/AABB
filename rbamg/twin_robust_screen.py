"""Screen of the robust twins: every operator x k x smoother x truncation (+ PyAMG RS/SA/AIR defaults); JSONL, resumable.
SPD operators: Galerkin twin (R = P'^T, adjoint pre/post smoothing);  nonsymmetric: injection twin (R = P#, Example 1)."""
import sys, json, os, time, itertools, numpy as np, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/user/AABB/rbamg')
from multiprocessing import Pool
from twin_robust import build, Solver, complexity
from twin_amg_problems import ROBUST
from twin_amg import build as pbuild, solve as psolve
NONSYM = ('stagnation', 'curved', 'counterflow', 'recirculating', 'boundary layer')
TRUNC = {'none': None, 'lump.05': {'kind': 'lump', 'tau': 0.05}, 'lump.1': {'kind': 'lump', 'tau': 0.1},
         'lump.2': {'kind': 'lump', 'tau': 0.2}, 'drop.1': {'kind': 'drop', 'tau': 0.1},
         'pmax6': {'kind': 'pmax', 'p': 6, 'tau': 0.05}, 'pattern2': {'kind': 'pattern', 'd': 2}}
SMOOTH_SPD = {'FF/FF': ('J', 'FF', 'FF'), 'GG/BB': ('G', 'GG', 'BB'), 'GHG/BKB': ('G', 'GHG', 'BKB')}
SMOOTH_NS = {'FF': ('J', 'FF', ''), 'FFF': ('J', 'FFF', ''), 'GG': ('G', 'GG', ''), 'GHG': ('G', 'GHG', '')}

def configs(prob):
    sm = SMOOTH_NS if prob in NONSYM else SMOOTH_SPD
    out = []
    for (sl, (rel, pre, post)), k, (tl, tr) in itertools.product(sm.items(), (0, 1, 2, 3), TRUNC.items()):
        if k == 0 and tl != 'none': continue
        if k > 0 and tl == 'none' and k > 1: continue
        cfg = dict(relax=rel, pre=pre, post=post, k=k, rmode='inj' if prob in NONSYM else 'gal',
                   W0='onepoint' if prob in ('stagnation', 'curved') else 'direct')
        if prob in NONSYM: cfg['filt'] = 1e-4
        if tr: cfg['trunc'] = tr
        out.append(('%s k%d %s' % (sl, k, tl), cfg))
    return out

def task(t):
    prob, m, lab, cfg = t
    A = ROBUST[prob](m); b = A @ np.random.default_rng(1).standard_normal(A.shape[0])
    t0 = time.time()
    try:
        if lab.startswith('PyAMG'):
            r = psolve(pbuild(A, lab.split()[1]), b, maxit=400); oc = r['oc']
        else:
            H = build(A, **cfg); r = Solver(H).solve(b, maxit=400); oc = complexity(H)[0]
        return dict(prob=prob, m=m, n=A.shape[0], v=lab, ok=r['ok'], wu=r['wu'], cyc=r['cyc'], fac=min(float(r['fac']), 99), oc=oc, t=time.time() - t0)
    except Exception as e:
        return dict(prob=prob, m=m, n=A.shape[0], v=lab, ok=False, err=repr(e)[:100], t=time.time() - t0)

if __name__ == '__main__':
    m2, m3, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    tasks = []
    for prob in ROBUST:
        m = m3 if '3D' in prob else m2
        for base in (('AIR', 'RS') if prob in NONSYM else ('RS', 'SA', 'AIR')): tasks.append((prob, m, 'PyAMG ' + base, None))
        tasks += [(prob, m, lab, cfg) for lab, cfg in configs(prob)]
    done = set()
    if os.path.exists(out):
        for l in open(out): r = json.loads(l); done.add((r['prob'], r['m'], r['v']))
    tasks = [t for t in tasks if (t[0], t[1], t[2]) not in done]
    print(len(tasks), 'tasks', flush=True)
    with Pool(4) as p, open(out, 'a') as f:
        for r in p.imap_unordered(task, tasks, chunksize=1):
            f.write(json.dumps(r, default=float) + '\n'); f.flush()
