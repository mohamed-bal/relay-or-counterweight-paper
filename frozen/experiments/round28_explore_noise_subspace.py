import json
import numpy as np
from round28_fingerprint import forward, top_units, fit_peer_map, unit_gains, D_IN, N_EV
from round26_unit_specific import train, mixing, ARMS, N_SEEDS

rows = []
for arm in ("LOWRANK", "FULLCOR", "IND"):
    for s in range(N_SEEDS):
        wt = train(arm, s, measure_fn=None)
        h1, block, grad, tp, a1 = forward(wt)
        rng = np.random.default_rng(28000 + s)
        rng.normal(size=(8000, D_IN))
        h = h1(rng.normal(size=(N_EV, D_IN)))
        g = grad(h)
        mix = mixing(arm, np.random.default_rng(26200 + s)).astype(np.float64)
        B = h[:, :, None] * mix[None]
        q, _ = np.linalg.qr(B)
        P = np.einsum("nik,njk->nij", q, q)
        aI = P @ a1
        aO = a1[None] - aI
        gI = np.einsum("nij,nj->ni", P, g)
        gO = g - gI
        kin = -np.sum(aI * gI) / np.sum(aI * aI)
        kout = -np.sum(aO * gO) / np.sum(aO * aO) if np.sum(aO * aO) > 1e-9 * np.sum(aI * aI) else float("nan")
        top, S = top_units(wt, s)
        for i in top:
            f = float(np.mean(P[:, i, i]))
            b = -g[:, i].mean() / a1[i]
            rows.append((arm, s, i, f, b, kin, kout, S))
        print(f"{arm:8s} s{s} kappa_in_noise {kin:+.2f} kappa_out {kout:+.2f} S {S:+.2f}", flush=True)
json.dump(rows, open("results/round28_explore_noise_subspace.json", "w"))
from scipy.stats import spearmanr
for arm in ("LOWRANK", "FULLCOR"):
    r = [x for x in rows if x[0] == arm]
    print(arm, "unit-level spearman(noise share of e_i, opposition -g_i/a1_i)", spearmanr([x[3] for x in r], [x[4] for x in r]))
r = [x for x in rows if x[0] != "IND"]
print("LOWRANK+FULLCOR", spearmanr([x[3] for x in r], [x[4] for x in r]))
