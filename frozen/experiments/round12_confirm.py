import json
import time

import numpy as np
import torch
from scipy.stats import mannwhitneyu

torch.set_default_dtype(torch.float32)

D_IN = 8
WIDTH = 16
STEPS = 3200
BATCH = 16
N_SEEDS = 10
TOP_K = 4


def make_teacher(seed=7777):
    g = np.random.default_rng(seed)
    w = g.normal(size=(4, D_IN)).astype(np.float32) * 0.8
    a = g.normal(size=4).astype(np.float32)
    return lambda x: np.tanh(x @ w.T) @ a


def coupling_stats(d, r):
    ed2 = float(np.mean(d * d))
    edr = float(np.mean(d * r))
    er2 = float(np.mean(r * r))
    c_rr = er2 / ed2 if ed2 > 0 else 0.0
    if c_rr < 1e-6 or np.std(r) == 0 or np.std(d) == 0:
        rho = 0.0
    else:
        rho = float(np.corrcoef(d, r)[0, 1])
    return dict(rho=rho, c_dr=edr / ed2 if ed2 > 0 else 0.0, c_rr=c_rr,
                kappa=-(2 * edr + er2) / ed2 if ed2 > 0 else None, ed2=ed2)


def calibration():
    g = np.random.default_rng(12000)
    x = g.normal(size=(30000, D_IN)).astype(np.float32)
    w = g.normal(size=D_IN).astype(np.float32)
    u = np.tanh(x @ g.normal(size=D_IN).astype(np.float32))
    h = np.tanh(x @ w)
    v, beta = 1.3, 0.05
    out = {}
    for alpha in (0.25, 0.5, 0.75, 1.0):
        ha = (1 - alpha) * h
        comp_clean = v * h
        comp_frozen = v * ha
        comp_full = v * ha + (v / beta) * np.tanh(beta * (h - ha))
        amp_clean = v * h + (v / beta) * np.tanh(beta * h)
        amp_frozen = v * ha + (v / beta) * np.tanh(beta * h)
        amp_full = v * ha + (v / beta) * np.tanh(beta * ha)
        null_clean = v * h + 0.8 * np.tanh(0.9 * u)
        null_frozen = v * ha + 0.8 * np.tanh(0.9 * u)
        null_full = null_frozen.copy()
        out[str(alpha)] = dict(
            COMP=coupling_stats(comp_frozen - comp_clean, comp_full - comp_frozen)["rho"],
            AMP=coupling_stats(amp_frozen - amp_clean, amp_full - amp_frozen)["rho"],
            NULL=coupling_stats(null_frozen - null_clean, null_full - null_frozen)["rho"],
        )
    ok = all(o["COMP"] <= -0.95 and o["AMP"] >= 0.95 and o["NULL"] == 0.0 for o in out.values())
    return out, ok


def train(arm, seed_idx):
    teacher = make_teacher()
    gd = np.random.default_rng(12100 + seed_idx)
    gm = np.random.default_rng(12200 + seed_idx)
    gn = np.random.default_rng(12300 + seed_idx)
    xtr = gd.normal(size=(4096, D_IN)).astype(np.float32)
    ytr = teacher(xtr)
    sy = float(ytr.std())
    torch.manual_seed(12000 + seed_idx)
    l1 = torch.nn.Linear(D_IN, WIDTH)
    l2 = torch.nn.Linear(WIDTH, WIDTH)
    v1 = torch.nn.Linear(WIDTH, 1)
    v2 = torch.nn.Linear(WIDTH, 1)
    params = [p for m in (l1, l2, v1, v2) for p in m.parameters()]
    opt = torch.optim.Adam(params, 3e-3)
    xt = torch.tensor(xtr)
    yt = torch.tensor(ytr)[:, None]
    p_drop = 0.2 if arm == "DO" else 0.0
    sigma = {"LN-low": 0.25, "LN-high": 0.5}.get(arm, 0.0) * sy
    for _ in range(STEPS):
        idx = torch.tensor(gd.integers(0, 4096, BATCH))
        xb, yb = xt[idx], yt[idx]
        if sigma > 0:
            yb = yb + torch.tensor(gn.normal(size=(BATCH, 1)).astype(np.float32) * sigma)
        h1 = torch.tanh(l1(xb))
        if p_drop > 0:
            mask = (gm.random(h1.shape) > p_drop).astype(np.float32) / (1 - p_drop)
            h1 = h1 * torch.tensor(mask)
        loss = ((v1(h1) + v2(torch.tanh(l2(h1))) - yb) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        h1 = torch.tanh(l1(xt))
        clean = float(((v1(h1) + v2(torch.tanh(l2(h1))) - yt) ** 2).mean()) / float(ytr.var())
    weights = dict(
        W1=l1.weight.detach().numpy(), b1=l1.bias.detach().numpy(),
        W2=l2.weight.detach().numpy(), b2=l2.bias.detach().numpy(),
        a1=v1.weight.detach().numpy().ravel(), c1=float(v1.bias.detach()),
        a2=v2.weight.detach().numpy().ravel(), c2=float(v2.bias.detach()),
    )
    return weights, teacher, clean


def measure(wt, teacher, seed_idx):
    g = np.random.default_rng(12400 + seed_idx)
    x_sel = g.normal(size=(4000, D_IN)).astype(np.float32)
    x_mu = g.normal(size=(8000, D_IN)).astype(np.float32)
    x_ev = g.normal(size=(8000, D_IN)).astype(np.float32)
    y_ev = teacher(x_ev)
    vy = float(y_ev.var())

    def h1f(x):
        return np.tanh(x @ wt["W1"].T + wt["b1"])

    def h2f(h1):
        return np.tanh(h1 @ wt["W2"].T + wt["b2"])

    def outf(h1, h2):
        return h1 @ wt["a1"] + wt["c1"] + h2 @ wt["a2"] + wt["c2"]

    hs = h1f(x_sel)
    ys = teacher(x_sel)
    ms = hs.mean(0)
    damage = []
    for i in range(WIDTH):
        ha = hs.copy()
        ha[:, i] = ms[i]
        damage.append(float(np.mean((outf(ha, h2f(ha)) - ys) ** 2)))
    top = list(np.argsort(damage)[::-1][:TOP_K])
    mu = h1f(x_mu).mean(0)
    h1 = h1f(x_ev)
    h2 = h2f(h1)
    y_clean = outf(h1, h2)
    units = []
    for i in top:
        ha = h1.copy()
        ha[:, i] = mu[i]
        y_frozen = outf(ha, h2)
        y_full = outf(ha, h2f(ha))
        s = coupling_stats(y_frozen - y_clean, y_full - y_frozen)
        s["unit"] = int(i)
        s["damage_frozen"] = s.pop("ed2") / vy
        units.append(s)
    return float(np.mean([u["rho"] for u in units])), units


def main():
    t0 = time.time()
    cal, cal_ok = calibration()
    print("gate0", cal_ok, json.dumps(cal), flush=True)
    result = dict(gate0=dict(passed=cal_ok, values=cal), arms={})
    if not cal_ok:
        json.dump(result, open("/home/user/genesis/round12_confirm_results.json", "w"), default=float)
        return
    for arm in ("NONE", "DO", "LN-low", "LN-high"):
        rows = []
        for s in range(N_SEEDS):
            wt, teacher, clean = train(arm, s)
            S, units = measure(wt, teacher, s)
            rows.append(dict(seed=s, S=S, clean_rel=clean, units=units))
        result["arms"][arm] = rows
        Ss = [r["S"] for r in rows]
        print(arm, "S", [round(v, 3) for v in Ss], "neg", sum(v < 0 for v in Ss),
              "clean_med", round(float(np.median([r["clean_rel"] for r in rows])), 5),
              round(time.time() - t0, 1), "s", flush=True)
    S = {a: [r["S"] for r in rows] for a, rows in result["arms"].items()}
    neg = {a: sum(v < 0 for v in vals) for a, vals in S.items()}
    pos = {a: sum(v > 0 for v in vals) for a, vals in S.items()}
    p_do = float(mannwhitneyu(S["DO"], S["NONE"], alternative="less").pvalue)
    p_lnh = float(mannwhitneyu(S["LN-high"], S["NONE"], alternative="less").pvalue)
    p_lnl = float(mannwhitneyu(S["LN-low"], S["NONE"], alternative="less").pvalue)
    h1 = neg["DO"] >= 8 and pos["NONE"] >= 8 and p_do < 0.01
    h2_full = neg["LN-high"] >= 8
    h2_partial = (not h2_full) and np.median(S["LN-high"]) < np.median(S["NONE"]) and p_lnh < 0.01
    h2_null = p_lnh >= 0.05
    result["tests"] = dict(
        medians={a: float(np.median(v)) for a, v in S.items()}, neg=neg, pos=pos,
        p_DO_lt_NONE=p_do, p_LNhigh_lt_NONE=p_lnh, p_LNlow_lt_NONE=p_lnl,
        H1=bool(h1), H2_full=bool(h2_full), H2_partial=bool(h2_partial), H2_null=bool(h2_null),
    )
    print("tests", json.dumps(result["tests"]), flush=True)
    json.dump(result, open("/home/user/genesis/round12_confirm_results.json", "w"), default=float)
    print("total", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
