import json
import sys

import numpy as np

import round13_mechanism as r13
import round23_shared as r23
import round25_sgd_noise as r25
from round12_confirm import coupling_stats, make_teacher
from round13_mechanism import measure

WIDTH = 16


def per_unit(wt, idx):
    teacher = make_teacher()
    g = np.random.default_rng(13400 + idx)
    x_sel = g.normal(size=(4000, 8)).astype(np.float32)
    x_mu = g.normal(size=(8000, 8)).astype(np.float32)
    x_ev = g.normal(size=(8000, 8)).astype(np.float32)

    def h1f(x):
        return np.tanh(x @ wt["W1"].T + wt["b1"])

    def h2f(h):
        return np.tanh(h @ wt["W2"].T + wt["b2"])

    def outf(h, h2):
        return h @ wt["a1"] + wt["c1"] + h2 @ wt["a2"] + wt["c2"]

    hs = h1f(x_sel)
    ys = teacher(x_sel)
    ms = hs.mean(0)
    h2s = h2f(hs)
    full, frozen = [], []
    for i in range(WIDTH):
        ha = hs.copy()
        ha[:, i] = ms[i]
        full.append(float(np.mean((outf(ha, h2f(ha)) - ys) ** 2)))
        frozen.append(float(np.mean((outf(ha, h2s) - outf(hs, h2s)) ** 2)))
    mu = h1f(x_mu).mean(0)
    h = h1f(x_ev)
    h2 = h2f(h)
    y = outf(h, h2)
    rho = [coupling_stats(outf(ha, h2) - y, outf(ha, h2f(ha)) - outf(ha, h2))["rho"]
           for ha in (np.where(np.arange(WIDTH) == i, mu[i], h) for i in range(WIDTH))]
    top_full = list(np.argsort(full)[::-1][:4])
    top_frozen = list(np.argsort(frozen)[::-1][:4])
    S_ref = measure(wt, teacher, idx, "NONE")[0]
    S_full = float(np.mean([rho[i] for i in top_full]))
    assert abs(S_full - S_ref) < 1e-9
    return dict(S_full=S_full, S_frozen=float(np.mean([rho[i] for i in top_frozen])),
                S_weighted=float(np.sum(np.array(rho) * np.array(frozen)) / np.sum(frozen)))


def r13_wt(arm, s):
    import torch
    teacher = make_teacher()
    gd = np.random.default_rng(13100 + s)
    gm = np.random.default_rng(13200 + s)
    gn = np.random.default_rng(13300 + s)
    xtr = gd.normal(size=(4096, 8)).astype(np.float32)
    ytr = teacher(xtr)
    torch.manual_seed(13000 + s)
    l1 = torch.nn.Linear(8, WIDTH)
    l2 = torch.nn.Linear(WIDTH, WIDTH)
    v1 = torch.nn.Linear(WIDTH, 1)
    v2 = torch.nn.Linear(WIDTH, 1)
    opt = torch.optim.Adam([p for m in (l1, l2, v1, v2) for p in m.parameters()], 3e-3)
    xt = torch.tensor(xtr)
    yt = torch.tensor(ytr)[:, None]
    for step in range(r13.STEPS + 1):
        if step in r13.CHECKPOINTS:
            measure(r13.snapshot(l1, l2, v1, v2), teacher, s, arm)
        if step == r13.STEPS:
            break
        idx = torch.tensor(gd.integers(0, 4096, 16))
        xb, yb = xt[idx], yt[idx]
        if arm == "INPUT":
            xb = xb + torch.tensor(gn.normal(size=xb.shape).astype(np.float32) * 0.5)
        h1 = torch.tanh(l1(xb))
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
        opt.zero_grad()
        loss.backward()
        opt.step()
    return r13.snapshot(l1, l2, v1, v2)


def summarize(name, rows):
    f = lambda k: (round(float(np.median([r[k] for r in rows])), 3), int(sum(r[k] < 0 for r in rows)))
    print(f"{name:18s} measure {f('S_full')} | top4 by frozen damage {f('S_frozen')} | all units damage-weighted {f('S_weighted')}", flush=True)


which = sys.argv[1]
out = {}
if which == "r23":
    for arm in r23.ARMS:
        out[arm] = [per_unit(r23.train(arm, s, checkpoints=(), measure_fn=None), 100 + s) for s in range(10)]
        summarize("R23 " + arm, out[arm])
if which == "r25":
    for arm in r25.ARMS:
        out[arm] = [per_unit(r25.train(arm, s, measure_fn=None), 200 + s) for s in range(10)]
        summarize("R25 " + arm, out[arm])
if which == "r13":
    for arm in ("NONE", "DO", "MULT", "ADD", "INPUT", "H2DO"):
        out[arm] = [per_unit(r13_wt(arm, s), s) for s in range(10)]
        summarize("R13 " + arm, out[arm])
json.dump(out, open(f"results/selection_reanalysis_{which}.json", "w"), indent=1)
