"""Smoother twins (beyond F-relaxation): P' = T_Q^k P0 with T_Q = I - QQ# M A, M = the base solver's OWN smoother on all
points (RS: symmetric Gauss-Seidel; AIR: F-F-C Jacobi), in-sweep dropping lumped onto the row's largest entry.
R = P'^T (SPD), the same twin on A^T ('PG', non-normal), or the base's R.  All 15 robust operators; JSONL, resumable.
usage: python twin_smoother_screen.py m2 m3 out.jsonl [spd]   (spd: SPD operators only)"""
import sys, json, os, time, numpy as np, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/user/AABB/rbamg')
import twin_setup_kernels as K
from twin_amg import build, solve
from twin_amg_problems import ROBUST
K.LUMP = True
NONSYM = ('stagnation', 'curved', 'counterflow', 'recirculating', 'boundary layer', 'centred recirc Pe0.9', 'centred const Pe4')
TW = {'.02/.05': dict(droptol=0.02, tau=0.05, smoother='base'), '.05/.1 p4': dict(droptol=0.05, tau=0.1, pmax=4, smoother='base')}

def configs(prob):
    out = []
    bases = ('RS', 'AIR') if prob in NONSYM else ('RS',)
    for base in bases:
        out.append(('PyAMG ' + base, base, None))
        for tl, tw in TW.items():
            for R in (('PG', 'base') if prob in NONSYM else ('Pp',)):
                if base == 'RS' and R == 'base' and prob in NONSYM: continue
                out.append(('%s twin %s R=%s' % (base, tl, R), base, dict(tw, R=R)))
    return out

if __name__ == '__main__':
    m2, m3, outf = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    done = set()
    if os.path.exists(outf):
        for l in open(outf): r = json.loads(l); done.add((r['prob'], r['m'], r['v']))
    with open(outf, 'a') as f:
        for prob in ROBUST:
            if len(sys.argv) > 4 and prob in NONSYM: continue
            m = m3 if '3D' in prob else m2; A = None
            for lab, base, tw in configs(prob):
                if (prob, m, lab) in done: continue
                if A is None: A = ROBUST[prob](m); b = A @ np.random.default_rng(1).standard_normal(A.shape[0])
                t0 = time.time()
                try:
                    r = solve(build(A, base, tw), b, maxit=400)
                    row = dict(prob=prob, m=m, n=A.shape[0], v=lab, ok=r['ok'], wu=r['wu'], cyc=r['cyc'], fac=min(float(r.get('fac', 99)), 99), oc=r['oc'])
                except Exception as e:
                    row = dict(prob=prob, m=m, n=A.shape[0], v=lab, ok=False, err=repr(e)[:100])
                row['t'] = time.time() - t0; f.write(json.dumps(row, default=float) + '\n'); f.flush()
