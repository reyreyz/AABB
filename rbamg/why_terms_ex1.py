"""Why extra expansion terms stop paying: Example 1 (injection method, F-relaxation), m = 48.

Basis [Ptilde Q], Ptilde = [I; Wt] ideal (Wt = -A_ff^{-1} A_fc), Pbar = [I 0], Qbar = [-Wt I]; F-relaxation T = I - Q D_ff^{-1} Q^T A,
K = I - D_ff^{-1} A_ff.  Relaxed interpolation W_s (s sweeps from W0): P_s = Ptilde - Q K^s What, What = Wt - W0.  Since T Ptilde = Ptilde,
T^nu = Ptilde Pbar + Q K^nu Qbar and, with Pi_s = P_s (R A P_s)^{-1} R A, R = [I 0] (injection),
    E(s, nu) = (I - Pi_s) T^nu = D_s + S_s,     D_s = (I - Pi_s) Q K^s What Pbar   (interpolation remainder: omitted terms)
                                                 S_s = (I - Pi_s) Q K^nu Qbar      (smoothing remainder: CR power)
Factors: ||K^s What|| (omitted terms), ||K^nu|| (CR power), ||(I - Pi_s) Q|| (restriction coupling: = 1 when R A Q = 0), ||R A Q|| = ||A_cf||.
Filter: F_s = E^filt - E, E^filt as the V-cycle's level 0 builds it (W and A_c from the filtered A).
V-cycle: E_V (full hierarchy) against E_TG (same level 0, exact coarse solve); E_V - E_TG = P (A_c^{-1} - B_c) R A T^nu is the coarse-level part;
E_c = level-1 V-cycle error map, K_1 = level-1 CR operator.
usage: python why_terms_ex1.py out.jsonl problem[,problem]
"""
import sys, json, warnings
import numpy as np, scipy.sparse as sp
warnings.filterwarnings('ignore')
from pyamg.strength import classical_strength_of_connection
from pyamg.classical.split import RS
from pyamg.classical.interpolate import one_point_interpolation
from pyamg.util.utils import filter_matrix_rows
from twin_amg_problems import csr32
import ex1_build, ex1_terms as ET

M = 48
LADDER = [(3, s) for s in (0, 1, 2, 3, 4, 6, 8)] + [(n, n) for n in (1, 2, 4, 6, 8)]
nrm = lambda X: float(np.linalg.norm(X, 2))
rho = lambda X: float(np.max(np.abs(np.linalg.eigvals(X))))


def emap(cyc, n, l=0):
    """dense error map e -> cycle(b = 0, x = e) on level l"""
    I = np.eye(n); return np.column_stack([cyc(np.zeros(n), I[:, j], l) for j in range(n)])


def build(A, theta, tau, nu, dP, levels):
    old = ex1_build.MAX_LEVELS; ex1_build.MAX_LEVELS = levels
    try: return ex1_build.build(A, theta=theta, W0='onepoint', dP=dP, pre='F' * nu, post='', filt=tau)
    finally: ex1_build.MAX_LEVELS = old


def run(name):
    mk, theta, tau = ET.PROBS[name]; A = mk(M); n = A.shape[0]
    As = csr32(A.copy()); filter_matrix_rows(As, tau, diagonal=True, lump=True)
    S = classical_strength_of_connection(As, theta=theta, norm='min'); spl = RS(S, second_pass=True)
    C, F = np.flatnonzero(spl == 1), np.flatnonzero(spl == 0); nc, nf = len(C), len(F); perm = np.concatenate([C, F])
    W0 = sp.csr_array(one_point_interpolation(As, S, spl))[F].toarray()
    Ap, Asp = A.toarray()[np.ix_(perm, perm)], As.toarray()[np.ix_(perm, perm)]
    Acc, Acf, Afc, Aff = Ap[:nc, :nc], Ap[:nc, nc:], Ap[nc:, :nc], Ap[nc:, nc:]
    d = np.diag(Aff); K = np.eye(nf) - Aff / d[:, None]
    Wt = -np.linalg.solve(Aff, Afc); What = Wt - W0
    Q = np.vstack([np.zeros((nc, nf)), np.eye(nf)]); Pbar = np.hstack([np.eye(nc), np.zeros((nc, nf))]); Qbar = np.hstack([-Wt, np.eye(nf)])
    TF = np.eye(n); TF[nc:, :] -= Ap[nc:, :] / d[:, None]
    sd = 1 / np.diag(Asp)[nc:]; sAff, sAfc, sAcc, sAcf = Asp[nc:, nc:], Asp[nc:, :nc], Asp[:nc, :nc], Asp[:nc, nc:]
    W, Wf, Ws, Wfs = W0.copy(), W0.copy(), {0: W0.copy()}, {0: W0.copy()}
    for j in range(1, 9):
        W = W - (Aff @ W + Afc) / d[:, None]; Ws[j] = W.copy()                  # unfiltered relaxation of W
        Wf = Wf - sd[:, None] * (sAff @ Wf + sAfc); Wfs[j] = Wf.copy()          # as the V-cycle builds it
    Kp = {0: np.eye(nf)}
    for j in range(1, 9): Kp[j] = K @ Kp[j - 1]
    out = dict(prob=name, m=M, n=n, nc=nc, rhoK=rho(K), RAQ=nrm(Acf), rows=[])
    for nu, s in LADDER:
        Ps = np.vstack([np.eye(nc), Ws[s]]); IPi = np.eye(n) - Ps @ np.linalg.solve(Acc + Acf @ Ws[s], Ap[:nc, :])
        Tn = np.linalg.matrix_power(TF, nu); E = IPi @ Tn
        IPiQ = IPi @ Q; D = IPiQ @ (Kp[s] @ What) @ Pbar; Sm = IPiQ @ Kp[nu] @ Qbar
        Pf = np.vstack([np.eye(nc), Wfs[s]]); Ef = (np.eye(n) - Pf @ np.linalg.solve(sAcc + sAcf @ Wfs[s], Ap[:nc, :])) @ Tn
        r = dict(nu=nu, s=s, E=nrm(E), D=nrm(D), S=nrm(Sm), Ffilt=nrm(Ef - E), Efilt=nrm(Ef), split_err=nrm(E - D - Sm),
                 omitted=nrm(Kp[s] @ What), CRpow=nrm(Kp[nu]), IPiQ=nrm(IPiQ), rhoE=rho(E))
        # V-cycle against two levels (both with the cycle's filtering)
        HV, HT = build(A, theta, tau, nu, s, 25), build(A, theta, tau, nu, s, 1)
        cv = lambda b, x, l, H=HV: H.cycle(b, x, l); ct = lambda b, x, l, H=HT: H.cycle(b, x, l)
        EV, ET_ = emap(cv, n), emap(ct, n)
        # cycle works in the original ordering; compare in it
        r.update(EV=nrm(EV), ETG=nrm(ET_), coarse=nrm(EV - ET_), rhoEV=rho(EV), rhoETG=rho(ET_), levels=len(HV.levels))
        if len(HV.levels) > 1:
            l1 = HV.levels[1]; n1 = l1.A.shape[0]
            Ec = emap(cv, n1, 1); K1 = np.eye(len(l1.F)) - l1.dF[:, None] * l1.Aff.toarray()
            r.update(Ec=nrm(Ec), rhoEc=rho(Ec), rhoK1=rho(K1), K1pow=nrm(np.linalg.matrix_power(K1, nu)))
        out['rows'].append(r); print(name, nu, s, {k: ('%.2e' % v if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    return out


if __name__ == '__main__':
    with open(sys.argv[1], 'a') as f:
        for name in sys.argv[2].split(','):
            f.write(json.dumps(run(name)) + '\n'); f.flush()
