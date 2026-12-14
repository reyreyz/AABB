# Why E^2 = 0 for half memory (k=2,3): conditions A_FF diagonal, W ideal, M_FF = A_FF, R = injection; and R Ah Q = 0 for half memory + closure.
import sys; sys.path.insert(0,'/home/user/AABB/rbamg')
import numpy as np
from unified_sweep import problems, smoothers, basis, configs
from unified_propagator_general_check import formula
nn=lambda X: np.linalg.norm(X,2)
m=15
def setup(pn,sn,Rm,k):
    As=problems(m)[pn]; A=As.toarray(); n=A.shape[0]; P,Q,Pb,Qb=basis(As,k); R=P.T if Rm=='PT' else Pb
    M=smoothers(A)[sn]; Mi=np.linalg.inv(M); Ah=Mi@A; T=np.eye(n)-Ah
    F=np.where(np.abs(Q).sum(1)>0)[0]; C=np.setdiff1d(np.arange(n),F)
    W=P[F]; Wid=-np.linalg.solve(A[np.ix_(F,F)],A[np.ix_(F,C)])
    return dict(n=n,nc=P.shape[1],k=k,A=A,Mi=Mi,Ah=Ah,T=T,P=P,Q=Q,Pb=Pb,Qb=Qb,R=R), A, M, F, C, W, Wid
print("Condition check and |E^2|/|E| for half memory, R=injection:")
for pn in ['poisson','aniso','rot-aniso','convdiff','recirc']:
    for sn in ['GS','Jac.67','Jac1.2']:
        for k in (2,3):
            d,A,M,F,C,W,Wid=setup(pn,sn,'inj',k); E=formula(d,*configs(k)['half mem'][:2],0)[0]
            AFFdiag=np.abs(A[np.ix_(F,F)]-np.diag(np.diag(A[np.ix_(F,F)]))).max()==0
            print(f"  {pn:9s} {sn:6s} k={k}: A_FF diagonal {AFFdiag!s:5s} |W-W_ideal|={np.abs(W-Wid).max():.0e} |M_FF-A_FF|={np.abs(M[np.ix_(F,F)]-A[np.ix_(F,F)]).max():.1e}  |E^2|/|E|={nn(E@E)/nn(E):.1e}")
print("\nJacobi 1.2, R=P^T, half mem + closure, k=2:")
d,A,M,F,C,W,Wid=setup('poisson','Jac1.2','PT',2); n=d['n']; I=np.eye(n)
P,Q,Pb,Qb,T,Ah,R=(d[x] for x in 'P Q Pb Qb T Ah R'.split()); K=Qb@T@Q; S=Q@K@K@Qb
P1=P+Q@Qb@T@P; Pi=P1@np.linalg.solve(R@Ah@P1,R@Ah); Fm=I-S+Pi@S
E=formula(d,*configs(2)['half mem+clos'][:2],0)[0]
D=Q@K@Qb@T@P@Pb  # dropped l=2 term, k-l=0
print("  |E - F^-1 (I-Pi) P2 Pbar| =",f"{nn(E-np.linalg.solve(Fm,(I-Pi)@D)):.1e}")
X=np.linalg.solve(Fm,(I-Pi)@Q)
for nm,Y in [("Pbar F^-1 (I-Pi) Q",Pb@X),("Qbar T P Pbar F^-1 (I-Pi) Q",Qb@T@P@Pb@X),("K Qbar T P",K@Qb@T@P),("Qbar T P",Qb@T@P),("K",K),("K^2",K@K),("Qbar T P Pbar Q K", Qb@T@P@Pb@Q@K)]:
    print(f"  |{nm}| = {nn(Y):.1e}")
print("  eig K (unique, rounded):", np.unique(np.round(np.linalg.eigvals(K).real,6))[:10])
