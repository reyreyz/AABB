import warnings; warnings.filterwarnings('ignore')
import numpy as np, json
from tg_exact import TG
from flow import flow, sin_angle
from swirl_scan import swirl
m=15; k=3; om=0.5; eps=3e-2
tg=TG(swirl(m,eps),m,k=k,omega=om); T=tg.T.toarray(); Ah=tg.Ah.toarray(); n=tg.n; C,F=tg.C,tg.F; nc=len(C)
mu,VR=np.linalg.eig(Ah); o=np.argsort(abs(mu)); mu,VR=mu[o],VR[:,o]; VL=np.linalg.inv(VR)
lam=np.sort(abs(np.linalg.eigvals(T)))[::-1]; opt=lam[nc]**k; rate=abs(mu[nc-1])/abs(mu[nc])
same=np.allclose(np.sort(abs(1-mu[:nc])),lam[:nc])
hp=flow(T,C,F,'inf',300); hr=flow(T.T,C,F,'inf',300); rows=[]
for t in range(len(hp)):
    P=np.zeros((n,nc)); P[C]=np.eye(nc); P[F]=hp[t]; R=np.zeros((n,nc)); R[C]=np.eye(nc); R[F]=hr[t]
    E=(np.eye(n)-P@np.linalg.solve(R.T@Ah@P,R.T@Ah))@np.linalg.matrix_power(T,k)
    rows.append(dict(t=t,sinP=sin_angle(P,VR[:,:nc]),sinR=sin_angle(R,VL[:nc].conj().T),rhoTG=float(max(abs(np.linalg.eigvals(E))))))
print('opt',opt,'rate',rate,'near-kernel==slowest:',same, rows[0], rows[-1])
json.dump(dict(problem='swirl',eps=eps,omega=om,m=m,k=k,opt=opt,rate=rate,rows=rows),open('flow_swirl.json','w'))
