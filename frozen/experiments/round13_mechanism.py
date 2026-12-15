import json
import time

import numpy as np
import torch
from scipy.stats import mannwhitneyu, spearmanr

from round12_confirm import calibration, coupling_stats, make_teacher

torch.set_default_dtype(torch.float32)

D_IN = 8
WIDTH = 16
STEPS = 3200
BATCH = 16
N_SEEDS = 10
TOP_K = 4
CHECKPOINTS = (0, 200, 400, 800, 1600, 3200)
ARMS = ("NONE", "DO", "MULT", "ADD", "INPUT", "H2DO", "RELU", "RELU-L1")


def h1_np(x, wt, arm):
    z = x @ wt["W1"].T + wt["b1"]
    return np.maximum(z, 0.0) if arm.startswith("RELU") else np.tanh(z)


def snapshot(l1, l2, v1, v2):
    return dict(
        W1=l1.weight.detach().numpy().copy(), b1=l1.bias.detach().numpy().copy(),
        W2=l2.weight.detach().numpy().copy(), b2=l2.bias.detach().numpy().copy(),
        a1=v1.weight.detach().numpy().ravel().copy(), c1=float(v1.bias.detach()),
        a2=v2.weight.detach().numpy().ravel().copy(), c2=float(v2.bias.detach()),
    )


def measure(wt, teacher, seed_idx, arm):
    g = np.random.default_rng(13400 + seed_idx)
    x_sel = g.normal(size=(4000, D_IN)).astype(np.float32)
    x_mu = g.normal(size=(8000, D_IN)).astype(np.float32)
    x_ev = g.normal(size=(8000, D_IN)).astype(np.float32)

    def h2f(h1):
        return np.tanh(h1 @ wt["W2"].T + wt["b2"])

    def outf(h1, h2):
        return h1 @ wt["a1"] + wt["c1"] + h2 @ wt["a2"] + wt["c2"]

    hs = h1_np(x_sel, wt, arm)
    ys = teacher(x_sel)
    ms = hs.mean(0)
    damage = []
    for i in range(WIDTH):
        ha = hs.copy()
        ha[:, i] = ms[i]
        damage.append(float(np.mean((outf(ha, h2f(ha)) - ys) ** 2)))
    top = list(np.argsort(damage)[::-1][:TOP_K])
    mu = h1_np(x_mu, wt, arm).mean(0)
    h1 = h1_np(x_ev, wt, arm)
    h2 = h2f(h1)
    y_clean = outf(h1, h2)
    rhos = []
    for i in top:
        ha = h1.copy()
        ha[:, i] = mu[i]
        rhos.append(coupling_stats(outf(ha, h2) - y_clean, outf(ha, h2f(ha)) - outf(ha, h2))["rho"])
    active = float(np.mean(h1 > 1e-6)) if arm.startswith("RELU") else None
    return float(np.mean(rhos)), active


def train(arm, s):
    teacher = make_teacher()
    gd = np.random.default_rng(13100 + s)
    gm = np.random.default_rng(13200 + s)
    gn = np.random.default_rng(13300 + s)
    xtr = gd.normal(size=(4096, D_IN)).astype(np.float32)
    ytr = teacher(xtr)
    torch.manual_seed(13000 + s)
    l1 = torch.nn.Linear(D_IN, WIDTH)
    l2 = torch.nn.Linear(WIDTH, WIDTH)
    v1 = torch.nn.Linear(WIDTH, 1)
    v2 = torch.nn.Linear(WIDTH, 1)
    opt = torch.optim.Adam([p for m in (l1, l2, v1, v2) for p in m.parameters()], 3e-3)
    xt = torch.tensor(xtr)
    yt = torch.tensor(ytr)[:, None]
    relu = arm.startswith("RELU")
    traj = {}
    for step in range(STEPS + 1):
        if step in CHECKPOINTS:
            traj[step] = measure(snapshot(l1, l2, v1, v2), teacher, s, arm)[0]
        if step == STEPS:
            break
        idx = torch.tensor(gd.integers(0, 4096, BATCH))
        xb, yb = xt[idx], yt[idx]
        if arm == "INPUT":
            xb = xb + torch.tensor(gn.normal(size=xb.shape).astype(np.float32) * 0.5)
        z1 = l1(xb)
        h1 = torch.relu(z1) if relu else torch.tanh(z1)
        if arm == "DO":
            h1 = h1 * torch.tensor((gm.random(h1.shape) > 0.2).astype(np.float32) / 0.8)
        elif arm == "MULT":
            h1 = h1 * (1 + torch.tensor(gn.normal(size=h1.shape).astype(np.float32) * 0.5))
        elif arm == "ADD":
            h1 = h1 + torch.tensor(gn.normal(size=h1.shape).astype(np.float32) * 0.3)
        h2 = torch.tanh(l2(h1))
        if arm == "H2DO":
            h2 = h2 * torch.tensor((gm.random(h2.shape) > 0.2).astype(np.float32) / 0.8)
        loss = ((v1(h1) + v2(h2) - yb) ** 2).mean()
        if arm == "RELU-L1":
            loss = loss + 1e-3 * h1.abs().mean() * WIDTH
        opt.zero_grad()
        loss.backward()
        opt.step()
    wt = snapshot(l1, l2, v1, v2)
    hfull = h1_np(xtr, wt, arm)
    pred = hfull @ wt["a1"] + wt["c1"] + np.tanh(hfull @ wt["W2"].T + wt["b2"]) @ wt["a2"] + wt["c2"]
    clean = float(np.mean((pred - ytr) ** 2) / ytr.var())
    S, active = measure(wt, teacher, s, arm)
    return dict(seed=s, S=S, active=active, clean_rel=clean, traj=traj)


def main():
    t0 = time.time()
    cal, ok = calibration()
    print("gate0", ok, flush=True)
    out = dict(gate0=dict(passed=ok, values=cal), arms={})
    if not ok:
        json.dump(out, open("/home/user/genesis/round13_mechanism_results.json", "w"), default=float)
        return
    for arm in ARMS:
        rows = [train(arm, s) for s in range(N_SEEDS)]
        out["arms"][arm] = rows
        Ss = [r["S"] for r in rows]
        print(arm, "S_med", round(float(np.median(Ss)), 3), "neg", sum(v < 0 for v in Ss),
              "clean_med", round(float(np.median([r["clean_rel"] for r in rows])), 5),
              round(time.time() - t0, 1), "s", flush=True)
    S = {a: [r["S"] for r in rows] for a, rows in out["arms"].items()}

    def p_less(a, b="NONE"):
        return float(mannwhitneyu(S[a], S[b], alternative="less").pvalue)

    def p_two(a, b="NONE"):
        return float(mannwhitneyu(S[a], S[b], alternative="two-sided").pvalue)

    act = [r["active"] for a in ("RELU", "RELU-L1") for r in out["arms"][a]]
    sv = [r["S"] for a in ("RELU", "RELU-L1") for r in out["arms"][a]]
    sp = spearmanr(act, sv)
    neg = {a: sum(v < 0 for v in vals) for a, vals in S.items()}
    tests = dict(
        medians={a: float(np.median(v)) for a, v in S.items()}, neg=neg,
        p_less_vs_NONE={a: p_less(a) for a in ARMS if a != "NONE"},
        p_two_vs_NONE={a: p_two(a) for a in ARMS if a != "NONE"},
        active_fraction={a: float(np.median([r["active"] for r in out["arms"][a]])) for a in ("RELU", "RELU-L1")},
        spearman_active_S=dict(rho=float(sp.correlation), p=float(sp.pvalue)),
    )
    tests["H3_moments_suffice"] = bool(neg["MULT"] >= 8)
    tests["H3_deletion_specific"] = bool(tests["p_two_vs_NONE"]["MULT"] >= 0.05)
    tests["H4_locus"] = bool(tests["p_two_vs_NONE"]["H2DO"] >= 0.05)
    tests["H5_bridge"] = bool(tests["medians"]["RELU-L1"] < tests["medians"]["NONE"]
                              and tests["p_less_vs_NONE"]["RELU-L1"] < 0.01
                              and sp.correlation > 0 and sp.pvalue < 0.05)
    out["tests"] = tests
    print("tests", json.dumps(tests, indent=1), flush=True)
    json.dump(out, open("/home/user/genesis/round13_mechanism_results.json", "w"), default=float)
    print("total", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
