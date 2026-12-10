import sys; sys.path.insert(0,'/home/user/AABB/rbamg')
import numpy as np, scipy.sparse as sp, twogrid as TG, emap_problems as PP
probs = {(f.split()[0], n): (g, kw) for f, P in PP.FAMILIES.items() for n, g, kw in P}
rho = lambda E: max(abs(np.linalg.eigvals(E)))
for key in [('F1','eps1e-02 th0.39'),('F3','recirc eps1e-04'),('F5','eps1e-06')]:
    g,kw=probs[key]; A=sp.csr_matrix(g(20,**kw)); Ad=A.toarray(); n=len(Ad); I=np.eye(n)
    for meth in ('RS','SA'):
        ml=TG.ml_E(A,meth); Q,P0,R0,_=TG.complement(A,meth,ml,'cf' if meth=='RS' else 'r0'); Q,P0,R0=Q.toarray(),P0.toarray(),R0.toarray()
        S=Q.T@Ad@Q; Pt=P0-Q@np.linalg.solve(S,Q.T@Ad@P0); Rt=R0-np.linalg.solve(S.T,Q.T@Ad.T@R0.T).T@Q.T
        Cc=I-Pt@np.linalg.solve(Rt@Ad@Pt,Rt@Ad); Qbar=np.linalg.pinv(np.hstack([Pt,Q]))[Pt.shape[1]:]
        Mf=np.linalg.inv(np.tril(Ad)); Mb=np.linalg.inv(np.triu(Ad)); Tf=I-Mf@Ad; Tb=I-Mb@Ad
        nm=Qbar@Tb@Q@Qbar@Tb@Q@Qbar@Tf@Q@Qbar@Tf@Q
        Tpf=I-Cc@Mf@Ad; Tpb=I-Cc@Mb@Ad                       # projected correction: x += Qcal M r, Qcal = Q Qbar = I - P~ Pbar
        E=Tpb@Tpb@Tpf@Tpf@Cc                                 # one coarse correction, then 4 projected sweeps
        print(key,meth,'rho NM %.4f  rho(T\'^4 C) %.4f  ||E - Q NM Qbar|| %.1e'%(rho(nm),rho(E),np.abs(E-Q@nm@Qbar).max()))
