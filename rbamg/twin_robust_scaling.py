"""Scaling of the fixed robust twin configurations (chosen once from the m = 127 screen) vs PyAMG defaults,
the classical counterpart (k = 0) and a variety of truncations.  JSONL, resumable."""
import sys, json, os, time, numpy as np, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/user/AABB/rbamg')
from multiprocessing import Pool
from twin_robust import build, Solver, complexity
from twin_amg_problems import ROBUST
from twin_amg import build as pbuild, solve as psolve
from twin_robust_screen import TRUNC
NONSYM = ('stagnation', 'curved', 'counterflow', 'recirculating', 'boundary layer', 'centred recirc Pe0.9', 'centred const Pe4')

def variants(prob):
    if prob in NONSYM:                       # Petrov-Galerkin twin (R' = [Z^T I], Z from A^T); injection twin kept for comparison
        W0 = 'onepoint' if prob in ('stagnation', 'curved') else 'direct'
        base = dict(relax='G', pre='GHG', post='GHG', rmode='pg', filt=1e-4, W0=W0, droptol=0.01)
        inj = dict(relax='G', pre='GHG', post='', rmode='inj', filt=1e-4, W0=W0, droptol=0.01)
        V = {'twin': dict(base, k=1, trunc=TRUNC['pmax6']), 'k0': dict(base, k=0),
             'lump.05': dict(base, k=1, trunc=TRUNC['lump.05']), 'lump.1': dict(base, k=1, trunc=TRUNC['lump.1']),
             'drop.1': dict(base, k=1, trunc=TRUNC['drop.1']), 'pattern2': dict(base, k=1, trunc=TRUNC['pattern2']),
             'inj twin': dict(inj, k=2, trunc=TRUNC['pmax6']), 'inj k0': dict(inj, k=0)}
        return V, ('AIR', 'RS')
    base = dict(relax='G', pre='GHG', post='BKB', rmode='gal', W0='direct', droptol=0.01)   # in-sweep drop, lumped
    V = {'twin': dict(base, k=1, trunc=TRUNC['pmax6']), 'k0': dict(base, k=0),
         'lump.1': dict(base, k=1, trunc=TRUNC['lump.1']), 'lump.2': dict(base, k=1, trunc=TRUNC['lump.2']),
         'pattern2': dict(base, k=1, trunc=TRUNC['pattern2']), 'drop.1': dict(base, k=1, trunc=TRUNC['drop.1'])}
    return V, ('RS', 'SA', 'AIR')

def task(t):
    prob, m, lab = t
    A = ROBUST[prob](m); b = A @ np.random.default_rng(1).standard_normal(A.shape[0]); t0 = time.time()
    try:
        if lab.startswith('PyAMG'):
            r = psolve(pbuild(A, lab.split()[1]), b, maxit=600); oc = r['oc']; ts = None
        else:
            H = build(A, **variants(prob)[0][lab]); ts = time.time() - t0
            r = Solver(H).solve(b, maxit=600); oc = complexity(H)[0]
        return dict(prob=prob, m=m, n=A.shape[0], v=lab, ok=r['ok'], wu=r['wu'], cyc=r['cyc'], fac=min(float(r['fac']), 99),
                    oc=oc, wus=[float(w) for w in r['wus']], res=[float(x) for x in r['res']], setup_s=ts, t=time.time() - t0)
    except Exception as e:
        return dict(prob=prob, m=m, n=A.shape[0], v=lab, ok=False, err=repr(e)[:100], t=time.time() - t0)

def _one(t, memgb=4.5, timeout=5400):
    """run one task in a fresh interpreter with an address-space cap; returns the result dict"""
    import subprocess
    code = ("import resource, json, sys; resource.setrlimit(resource.RLIMIT_AS, (%d, %d)); sys.path.insert(0, '/home/user/AABB/rbamg'); "
            "from twin_robust_scaling import task; r = task(%r); "
            "r['maxrss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024; print('RESULT' + json.dumps(r, default=float))"
            % (int(memgb * 2**30), int(memgb * 2**30), tuple(t)))
    try:
        p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=timeout,
                           env=dict(os.environ, OPENBLAS_NUM_THREADS='1'))
        for line in p.stdout.splitlines():
            if line.startswith('RESULT'): return json.loads(line[6:])
        return dict(prob=t[0], m=t[1], v=t[2], ok=False, err='killed/oom: ' + p.stderr[-200:])
    except subprocess.TimeoutExpired:
        return dict(prob=t[0], m=t[1], v=t[2], ok=False, err='timeout')


if __name__ == '__main__':
    from concurrent.futures import ThreadPoolExecutor, as_completed
    out = sys.argv[1]; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    M2 = (127, 255, 511, 1023); M3 = (24, 40, 64, 80)
    tasks = []
    for i in range(4):
        for prob in ROBUST:
            m = (M3 if '3D' in prob else M2)[i]; V, bases = variants(prob)
            tasks += [(prob, m, 'PyAMG ' + b) for b in bases] + [(prob, m, v) for v in V]
    done = set()
    if os.path.exists(out):
        for l in open(out): r = json.loads(l); done.add((r['prob'], r['m'], r['v']))
    tasks = [t for t in tasks if t not in done]
    print(len(tasks), 'tasks', flush=True)
    with ThreadPoolExecutor(nw) as ex, open(out, 'a') as f:
        futs = [ex.submit(_one, t) for t in tasks]
        for fu in as_completed(futs):
            f.write(json.dumps(fu.result(), default=float) + '\n'); f.flush()
