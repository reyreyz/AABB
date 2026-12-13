"""One T' before the coarse correction and one T after (k = 1): 'qCa', and its mirror 'aCq'; V-cycle, as ml_order.py.
usage: python ml_order1.py out.jsonl m part nparts"""
import sys, ml_order as MO
MO.V = {'qCa': ([('q', 'f')], [('a', 'f')]), 'aCq': ([('a', 'f')], [('q', 'f')])}
if __name__ == '__main__':
    exec(compile(open(MO.__file__).read().split("if __name__ == '__main__':")[1].replace('\n    ', '\n'), 'ml_order1', 'exec'),
         dict(vars(MO), sys=sys))
