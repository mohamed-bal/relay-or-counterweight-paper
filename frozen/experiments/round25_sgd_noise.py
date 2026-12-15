import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import mannwhitneyu

from round12_confirm import calibration, make_teacher
from round13_mechanism import measure, snapshot

torch.set_default_dtype(torch.float32)

PROTOCOL = "R25_protocol.md"
D_IN = 8
WIDTH = 16
STEPS = 3200
N_SEEDS = 10
SIGMA = 0.5
ARMS = dict(B16=(16, None), B2=(2, None), B256=(256, None),
            WN_W1=(16, "W1"), WN_V1=(16, "V1"), WN_W2=(16, "W2"))


def jitter(w, gn, scale):
    if scale == 0:
        return w
    return w * (1 + torch.tensor(gn.normal(size=tuple(w.shape)).astype(np.float32) * scale))


def forward(l1, l2, v1, v2, xb, site, gn, scale):
    s1, s2, sv = (scale if site == k else 0 for k in ("W1", "W2", "V1"))
    h1 = torch.tanh(F.linear(xb, jitter(l1.weight, gn, s1), jitter(l1.bias, gn, s1)))
    h2 = torch.tanh(F.linear(h1, jitter(l2.weight, gn, s2), jitter(l2.bias, gn, s2)))
    return F.linear(h1, jitter(v1.weight, gn, sv), v1.bias) + v2(h2)


def train(arm, s, steps=STEPS, scale=SIGMA, measure_fn=measure):
    bs, site = ARMS[arm]
    teacher = make_teacher()
    gd = np.random.default_rng(25100 + s)
    gn = np.random.default_rng(25300 + s)
    xtr = gd.normal(size=(4096, D_IN)).astype(np.float32)
    ytr = teacher(xtr)
    torch.manual_seed(25000 + s)
    l1 = torch.nn.Linear(D_IN, WIDTH)
    l2 = torch.nn.Linear(WIDTH, WIDTH)
    v1 = torch.nn.Linear(WIDTH, 1)
    v2 = torch.nn.Linear(WIDTH, 1)
    opt = torch.optim.Adam([p for m in (l1, l2, v1, v2) for p in m.parameters()], 3e-3)
    xt = torch.tensor(xtr)
    yt = torch.tensor(ytr)[:, None]
    for _ in range(steps):
        idx = torch.tensor(gd.integers(0, 4096, bs))
        loss = ((forward(l1, l2, v1, v2, xt[idx], site, gn, scale) - yt[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    wt = snapshot(l1, l2, v1, v2)
    if measure_fn is None:
        return wt
    hfull = np.tanh(xtr @ wt["W1"].T + wt["b1"])
    pred = hfull @ wt["a1"] + wt["c1"] + np.tanh(hfull @ wt["W2"].T + wt["b2"]) @ wt["a2"] + wt["c2"]
    clean = float(np.mean((pred - ytr) ** 2) / ytr.var())
    return dict(seed=s, S=measure_fn(wt, teacher, 200 + s, "NONE")[0], clean_rel=clean)


def p_less(a, b):
    return float(mannwhitneyu(a, b, alternative="less").pvalue)


def neg(v):
    return int(sum(x < 0 for x in v))


def analyse(out):
    S = {a: [r["S"] for r in rows] for a, rows in out["arms"].items()}
    t = dict(medians={a: float(np.median(v)) for a, v in S.items()}, neg={a: neg(v) for a, v in S.items()},
             clean_rel_median={a: float(np.median([r["clean_rel"] for r in rows])) for a, rows in out["arms"].items()},
             p_B2_less_B256=p_less(S["B2"], S["B256"]),
             p_WN_less_B16={a: p_less(S[a], S["B16"]) for a in ("WN_W1", "WN_V1", "WN_W2")})
    med = t["medians"]
    if t["neg"]["B2"] >= 8:
        t["H25_1"] = "SGD_NOISE_SUFFICES"
    elif t["p_B2_less_B256"] < 0.05 and med["B2"] < med["B16"] < med["B256"]:
        t["H25_1"] = "SGD_NOISE_SHIFTS"
    else:
        t["H25_1"] = "NO_EFFECT"
    up = t["neg"]["WN_W1"] >= 8 and t["p_WN_less_B16"]["WN_W1"] < 0.01
    down = t["neg"]["WN_V1"] <= 5 and t["neg"]["WN_W2"] <= 5
    t["H25_2"] = "SUPPORTED" if up and down else "NOT_SUPPORTED"
    return t


def selftest():
    ok = True
    ref = train("B16", 0, steps=40, measure_fn=None)
    for arm in ("WN_W1", "WN_V1", "WN_W2"):
        w = train(arm, 0, steps=40, scale=0.0, measure_fn=None)
        same = all(np.array_equal(ref[k], w[k]) for k in ref)
        print(f"scale 0 {arm} identical to B16: {same}")
        ok &= same
    w = torch.ones(400, 400)
    f = jitter(w, np.random.default_rng(1), SIGMA)
    m, v = float(f.mean()), float(f.var())
    print(f"weight noise factor mean {m:.3f} var {v:.3f}")
    ok &= abs(m - 1) < 0.01 and abs(v - 0.25) < 0.01
    torch.manual_seed(0)
    l1, l2, v1, v2 = (torch.nn.Linear(8, 16), torch.nn.Linear(16, 16), torch.nn.Linear(16, 1), torch.nn.Linear(16, 1))
    x = torch.randn(32, 8)
    with torch.no_grad():
        base = v1(torch.tanh(l1(x))) + v2(torch.tanh(l2(torch.tanh(l1(x)))))
        same = float((forward(l1, l2, v1, v2, x, None, None, SIGMA) - base).abs().max())
        print(f"forward without noise = plain network: {same:.1e}")
        ok &= same < 1e-6
        for site in ("W1", "V1", "W2"):
            moved = float((forward(l1, l2, v1, v2, x, site, np.random.default_rng(3), SIGMA) - base).abs().max())
            print(f"site {site}: output moves {moved:.2e}")
            ok &= moved > 0
    cal, cal_ok = calibration()
    print("gate0 calibration", cal_ok)
    ok &= cal_ok
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=os.path.join("results", "round25_sgd_noise.json"))
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    t0 = time.time()
    cal, ok = calibration()
    out = dict(protocol_sha256=sha(PROTOCOL), script_sha256=sha(__file__), gate0=dict(passed=ok, values=cal), arms={})
    print("gate0", ok, flush=True)
    if ok:
        for arm in ARMS:
            rows = [train(arm, s) for s in range(N_SEEDS)]
            out["arms"][arm] = rows
            Ss = [r["S"] for r in rows]
            print(f"{arm:6s} S_med {np.median(Ss):+.3f} neg {neg(Ss)}/10 "
                  f"clean_med {np.median([r['clean_rel'] for r in rows]):.5f} {time.time() - t0:.0f}s", flush=True)
        out["tests"] = analyse(out)
        print(json.dumps(out["tests"], indent=1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
