"""Checks for the volume-flow note (tex/volflow.tex, Appendix B).
(i) rank T for coloured smoothers;  (ii) with n_c = rank G every chart of finite volume gives E = 0 for P = G E_C;
(iii) at vertices reached by the flow: flow-stability B_ji < 1 vs exchange-stability rho_ji <= 1;
(iv) ||E||_A for P = G E_C (smoothed injection) at the QR / flow charts."""
import json, sys
import numpy as np
import scipy.linalg as sla
sys.argv = sys.argv[:1]
exec(open("vol_flow.py").read().replace('if __name__ == "__main__":', 'if False:'))


def normEA(A, P, T):
    w, Q = np.linalg.eigh(A); Ah, Aih = (Q * np.sqrt(w)) @ Q.T, (Q / np.sqrt(w)) @ Q.T
    E = (I - P @ np.linalg.pinv(P.T @ A @ P, rcond=1e-12) @ (P.T @ A)) @ T
    return float(np.linalg.norm(Ah @ E @ Aih, 2))


def stab(G, C):
    W = G[:, C]; Si = np.linalg.inv(W.T @ W); B = Si @ (W.T @ G)
    r2 = np.maximum(np.sum(G * G, 0) - np.sum((W.T @ G) * B, 0), 0)
    rho2 = np.outer(np.diag(Si), r2) + B ** 2
    mask = np.ones_like(B, bool); mask[np.arange(len(C)), C] = False
    return float(B[mask].max()), float(np.sqrt(rho2[mask].max()))


out = {}
rng = np.random.default_rng(0)
for eps, sm in [(1.0, "rbgs"), (0.01, "yline-zebra"), (1.0, "jacobi")]:
    A, M, T, G = problem(eps, sm)
    s = np.linalg.svd(T, compute_uv=False); rT = int(np.sum(s > 1e-10 * s[0]))
    sg = np.linalg.svd(G, compute_uv=False); rG = int(np.sum(sg > 1e-10 * sg[0]))
    rec = {"rank_T": rT, "rank_G": rG}
    if rT < n:
        piv = sla.qr(G, pivoting=True, mode="r")[1][:rG]
        rec["E_qr_chart"] = normEA(A, G[:, piv], T)
        Es = []
        for _ in range(3):                                         # random charts of size rank G
            C = np.sort(rng.permutation(n)[:rG])
            sv = np.linalg.svd(G[:, C], compute_uv=False)
            Es.append([int(np.sum(sv > 1e-10 * sv[0])), normEA(A, G[:, C], T)])   # [rank of G E_C, ||E||_A]
        rec["random_charts_rank_E"] = Es
    for nc in (225,):
        piv = np.sort(sla.qr(G, pivoting=True, mode="r")[1][:nc])
        C, Y, hist = flow(G, nc, steps=1500, eta=0.15); C = np.unique(C)
        if len(C) == nc:
            rec[f"flow nc={nc}: max B_ji, max rho_ji"] = stab(G, C)
            Ce, _ = exchanges(G, C); rec[f"flow+exch nc={nc}: max B_ji, max rho_ji"] = stab(G, Ce)
            rec[f"E_A smoothed injection: qr, flow, flow+exch (nc={nc})"] = [normEA(A, G[:, piv], T), normEA(A, G[:, C], T), normEA(A, G[:, Ce], T)]
    out[f"eps={eps:g}, {sm}"] = rec
    print(eps, sm, rec, flush=True)
json.dump(out, open("results/vol_flow_checks.json", "w"), indent=1)
