import json
import time

import numpy as np
import torch
from scipy.stats import spearmanr

from round12_confirm import coupling_stats, make_teacher

torch.set_num_threads(1)
torch.set_default_dtype(torch.float32)

D_IN = 8
WIDTH = 16
STEPS = 3200
BATCH = 16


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
    for _ in range(STEPS):
        idx = torch.tensor(gd.integers(0, 4096, BATCH))
        xb, yb = xt[idx], yt[idx]
        h1 = torch.tanh(l1(xb))
        if arm == "DO":
            h1 = h1 * torch.tensor((gm.random(h1.shape) > 0.2).astype(np.float32) / 0.8)
        elif arm == "MULT":
            h1 = h1 * (1 + torch.tensor(gn.normal(size=h1.shape).astype(np.float32) * 0.5))
        loss = ((v1(h1) + v2(torch.tanh(l2(h1))) - yb) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(W1=l1.weight.detach().numpy(), b1=l1.bias.detach().numpy(),
                W2=l2.weight.detach().numpy(), b2=l2.bias.detach().numpy(),
                a1=v1.weight.detach().numpy().ravel(), c1=float(v1.bias.detach()),
                a2=v2.weight.detach().numpy().ravel(), c2=float(v2.bias.detach()))


def ridge_r2(Xa, ya, Xb, yb, lam=1e-3):
    ma, my = Xa.mean(0), ya.mean()
    A = Xa - ma
    beta = np.linalg.solve(A.T @ A / len(A) + lam * np.eye(A.shape[1]), A.T @ (ya - my) / len(A))
    pred = (Xb - ma) @ beta + my
    return float(1 - np.mean((pred - yb) ** 2) / np.var(yb))


def analyse(wt, s):
    g = np.random.default_rng(15400 + s)
    xa = g.normal(size=(6000, D_IN)).astype(np.float32)
    xb = g.normal(size=(6000, D_IN)).astype(np.float32)
    h1f = lambda x: np.tanh(x @ wt["W1"].T + wt["b1"])
    h2f = lambda h: np.tanh(h @ wt["W2"].T + wt["b2"])
    outf = lambda h, h2: h @ wt["a1"] + wt["c1"] + h2 @ wt["a2"] + wt["c2"]
    ha, hb = h1f(xa), h1f(xb)
    mu = ha.mean(0)
    y_clean = outf(hb, h2f(hb))
    r2s, cdrs, rhos = [], [], []
    for i in range(WIDTH):
        rest = [j for j in range(WIDTH) if j != i]
        r2s.append(ridge_r2(ha[:, rest], ha[:, i], hb[:, rest], hb[:, i]))
        h = hb.copy()
        h[:, i] = mu[i]
        fr = outf(h, h2f(hb))
        st = coupling_stats(fr - y_clean, outf(h, h2f(h)) - fr)
        cdrs.append(st["c_dr"])
        rhos.append(st["rho"])
    sp = spearmanr(r2s, cdrs).correlation
    return dict(seed=s, spearman_r2_cdr=float(sp), r2=r2s, c_dr=cdrs, rho=rhos)


def main():
    t0 = time.time()
    out = {}
    for arm in ("NONE", "DO", "MULT"):
        rows = [analyse(train(arm, s), s) for s in range(10)]
        out[arm] = rows
        sps = [r["spearman_r2_cdr"] for r in rows]
        print(arm, "spearman per seed", [round(v, 2) for v in sps], "neg", sum(v < 0 for v in sps),
              round(time.time() - t0), "s", flush=True)
    neg = {a: sum(r["spearman_r2_cdr"] < 0 for r in rows) for a, rows in out.items()}
    verdict = dict(neg=neg, D_supported=bool(neg["DO"] >= 8 and neg["MULT"] >= 8 and neg["NONE"] <= 7),
                   D_falsified=bool(neg["DO"] <= 6 or neg["MULT"] <= 6))
    out["verdict"] = verdict
    print(json.dumps(verdict))
    json.dump(out, open("/home/user/genesis/round15_denoise_results.json", "w"), default=float)


if __name__ == "__main__":
    main()
