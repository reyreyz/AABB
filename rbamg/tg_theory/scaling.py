import warnings; warnings.filterwarnings('ignore')
import numpy as np, json, sys
from tg_exact import TG, problem
out=[]
for name in ['poisson','aniso','wind','swirl']:
    for m in [15,31,63,127]:
        for k in [3,8]:
            tg=TG(problem(name,m),m,k=k)
            r=dict(problem=name,m=m,k=k,markov=tg.specrad((0,0,0,0)),genmarkov=tg.specrad((k,k,0,0)),nm=tg.specrad((k,k,k,k)))
            out.append(r); print(r,flush=True); json.dump(out,open('scaling.json','w'))
