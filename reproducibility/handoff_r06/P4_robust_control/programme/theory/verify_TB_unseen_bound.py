"""Programme theory T-B (unseen-input certificate for linear surrogates), checked on the frozen Paper 2 results.

Statement. Let Lambda, Lambda_hat be linear maps on 2x2 matrices and rho = sum_i c_i rho_i with the tomographic inputs
rho_i in {|0><0|, |1><1|, |+><+|, |+i><+i|} (unique real c_i, sum c_i = 1). Then
    D(Lambda_hat(rho), Lambda(rho)) <= sum_i |c_i| D(Lambda_hat(rho_i), Lambda(rho_i)),
with K(rho) = sum_i |c_i| <= 1 + sqrt(2) + ... (max over the Bloch ball computed below). For nonlinear surrogates no such
certificate exists. Check: every (set, time, unseen state, seed) of the Paper 2 R2 models on D2 test.
"""
import json
import os

import numpy as np

ROOT = "F:/Quantum_Claude/paper2_nm/results2"
TE = dict(np.load(os.path.join(ROOT, "run", "traj_errors.npz")))
D2 = np.load(os.path.join(ROOT, "D2", "D2.npz"), allow_pickle=False)
splits = json.load(open("F:/Quantum_Claude/paper2_nm/ledgers/splits.json"))
names = [str(n) for n in D2["names"]]
idx = {n: i for i, n in enumerate(names)}
test = [n for n in splits["D2"]["test"] if n in idx]
rho0 = D2["rho0"][[idx[n] for n in test]]  # [M, 6, 2, 2]


def coeffs(rho):
    r = np.real([rho[0, 1] + rho[1, 0], 1j * (rho[0, 1] - rho[1, 0]), rho[0, 0] - rho[1, 1]])
    rx, ry, rz = r
    return np.array([(1 - rx - ry + rz) / 2, (1 - rx - ry - rz) / 2, rx, ry])


# worst-case constant over the Bloch ball (dense sampling of the sphere suffices: K is convex in r)
u = np.random.default_rng(0).normal(size=(200000, 3))
u /= np.linalg.norm(u, axis=1, keepdims=True)
K = np.abs(np.stack([(1 - u[:, 0] - u[:, 1] + u[:, 2]) / 2, (1 - u[:, 0] - u[:, 1] - u[:, 2]) / 2, u[:, 0], u[:, 1]], 1)).sum(1)
rows = {}
for model in ("CPTP-ME (W8,dM2)", "GRU-AR", "Banchi-RNN", "AIQD-su(2)"):
    viol = tot = 0
    ratios = []
    for s in (0, 1, 2):
        e = TE[f"R2|{model}|{s}|d2_test"]  # [M, 6, 201] trace distances
        for m in range(len(test)):
            for k in (4, 5):
                c = np.abs(coeffs(rho0[m, k]))
                bound = (c[:, None] * e[m, :4]).sum(0)
                lhs = e[m, k]
                ok = lhs <= bound + 1e-5  # float32 rollouts
                viol += int((~ok[1:]).sum())
                tot += len(ok) - 1
                ratios.append(np.median(lhs[1:] / np.maximum(bound[1:], 1e-9)))
    rows[model] = dict(violations=viol, checks=tot, violation_frac=viol / tot, median_lhs_over_bound=float(np.median(ratios)))
res = dict(K_max_over_ball=float(K.max()), K_unseen_states_mean=float(np.mean([np.abs(coeffs(r)).sum() for r in rho0[:, 4:].reshape(-1, 2, 2)])),
           per_model=rows, PASS_linear_model=rows["CPTP-ME (W8,dM2)"]["violations"] == 0)
os.makedirs("F:/Quantum_Claude/programme/theory", exist_ok=True)
json.dump(res, open("F:/Quantum_Claude/programme/theory/verify_TB_unseen_bound.json", "w"), indent=1)
print(json.dumps(res, indent=1))
