"""Screen of the Petrov-Galerkin twin (R' = [Z^T I], Z from A^T) vs the injection twin and PyAMG AIR/RS on the
non-normal operators (upwind, centred, non-M); JSONL, resumable.  usage: python twin_robust_pg_screen.py m out.jsonl [nproc]"""
import sys, json, os, itertools, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/user/AABB/rbamg')
from multiprocessing import Pool
from twin_robust_screen import task
PROBS = ('stagnation', 'curved', 'counterflow', 'recirculating', 'boundary layer',
         'centred recirc Pe0.9', 'centred const Pe4', 'rotated aniso FE')
TRUNC = {'pmax6': {'kind': 'pmax', 'p': 6, 'tau': 0.05}, 'lump.1': {'kind': 'lump', 'tau': 0.1}}
SMOOTH = {'GHG': ('G', 'GHG', ''), 'GHG/GHG': ('G', 'GHG', 'GHG'), 'FFC': ('J', '', 'FFC')}

def configs(prob):
    out = []
    for rm, (sl, (rel, pre, post)), k, (tl, tr) in itertools.product(('inj', 'pg'), SMOOTH.items(), (1, 2), TRUNC.items()):
        cfg = dict(relax=rel, pre=pre, post=post, k=k, rmode=rm, trunc=tr, filt=1e-4,
                   W0='onepoint' if prob in ('stagnation', 'curved') else 'direct')
        out.append(('%s %s k%d %s' % (rm, sl, k, tl), cfg))
    return out

if __name__ == '__main__':
    m, out = int(sys.argv[1]), sys.argv[2]; npr = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    tasks = []
    for prob in PROBS:
        tasks += [(prob, m, 'PyAMG ' + b, None) for b in ('AIR', 'RS')]
        tasks += [(prob, m, lab, cfg) for lab, cfg in configs(prob)]
    done = set()
    if os.path.exists(out):
        for l in open(out): r = json.loads(l); done.add((r['prob'], r['m'], r['v']))
    tasks = [t for t in tasks if (t[0], t[1], t[2]) not in done]
    print(len(tasks), 'tasks', flush=True)
    with Pool(npr) as p, open(out, 'a') as f:
        for r in p.imap_unordered(task, tasks, chunksize=1):
            f.write(json.dumps(r, default=float) + '\n'); f.flush()
