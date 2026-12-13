"""Add-on to ml_theoryT.py: pyamg's own hierarchy with the line-block smoother of the method (MT.set_blk), the matched
control for the smoother (E_blk of the scaling study).  usage: python ml_theoryT_blk.py out.jsonl m part nparts"""
import sys, os, json, time
import scipy.sparse as sp, ml_twin as MT, ml_twin_run as R
from ml_theoryT import CASES

if __name__ == '__main__':
    out, m, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    done = {(d['fam'], d['prob'], d['method']) for d in map(json.loads, open(out))} if os.path.exists(out) else set()
    for fam, name, meth in CASES[part::nparts]:
        if (fam, name, meth) in done: continue
        g, kw = R.G[fam][name]; A = sp.csr_matrix(g(m, **kw)); o = dict(fam=fam, prob=name, method=meth, m=m); t0 = time.time()
        try:
            ml = MT.ml_full(A, meth, 50); MT.set_blk(ml, meth); st = MT.ml_work(ml, meth, 'blk')
            o['pyamg_blk'] = dict(W=st['W']); o['pyamg_blk']['rho'], o['pyamg_blk']['its'] = MT.measure(MT.pyamg_cycle(ml), A, it=80)
        except Exception as ex: o['err'] = repr(ex)[:200]
        o['t'] = time.time() - t0
        with open(out, 'a') as fh: fh.write(json.dumps(o) + '\n')
        print(json.dumps(o), flush=True)
