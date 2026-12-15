import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import mannwhitneyu

from round12_confirm import calibration, make_teacher
from round13_mechanism import measure, snapshot

torch.set_default_dtype(torch.float32)

PROTOCOL = "R26_protocol.md"
D_IN = 8
WIDTH = 16
STEPS = 3200
BATCH = 16
N_SEEDS = 10
SIGMA = 0.5
RANK = 2
ARMS = ("NONE", "IND", "LOWRANK", "FULLCOR")


def mixing(arm, g):
    if arm == "IND":
        return np.eye(WIDTH, dtype=np.float32)
    if arm == "FULLCOR":
        return np.ones((WIDTH, 1), dtype=np.float32)
    u = g.normal(size=(WIDTH, RANK)).astype(np.float32)
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def noise(mix, n, gn):
    z = gn.normal(size=(n, mix.shape[1])).astype(np.float32)
    return torch.tensor(z @ mix.T)


def train(arm, s, steps=STEPS, measure_fn=measure):
    teacher = make_teacher()
    gd = np.random.default_rng(26100 + s)
    gn = np.random.default_rng(26300 + s)
    mix = mixing(arm, np.random.default_rng(26200 + s))
    xtr = gd.normal(size=(4096, D_IN)).astype(np.float32)
    ytr = teacher(xtr)
    torch.manual_seed(26000 + s)
    l1 = torch.nn.Linear(D_IN, WIDTH)
    l2 = torch.nn.Linear(WIDTH, WIDTH)
    v1 = torch.nn.Linear(WIDTH, 1)
    v2 = torch.nn.Linear(WIDTH, 1)
    opt = torch.optim.Adam([p for m in (l1, l2, v1, v2) for p in m.parameters()], 3e-3)
    xt = torch.tensor(xtr)
    yt = torch.tensor(ytr)[:, None]
    for _ in range(steps):
        idx = torch.tensor(gd.integers(0, 4096, BATCH))
        h1 = torch.tanh(l1(xt[idx]))
        if arm != "NONE":
            h1 = h1 * (1 + SIGMA * noise(mix, BATCH, gn))
        loss = ((v1(h1) + v2(torch.tanh(l2(h1))) - yt[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    wt = snapshot(l1, l2, v1, v2)
    if measure_fn is None:
        return wt
    hfull = np.tanh(xtr @ wt["W1"].T + wt["b1"])
    pred = hfull @ wt["a1"] + wt["c1"] + np.tanh(hfull @ wt["W2"].T + wt["b2"]) @ wt["a2"] + wt["c2"]
    clean = float(np.mean((pred - ytr) ** 2) / ytr.var())
    return dict(seed=s, S=measure_fn(wt, teacher, 300 + s, "NONE")[0], clean_rel=clean)


def verdict(S, arm):
    p_more = float(mannwhitneyu(S[arm], S["IND"], alternative="greater").pvalue)
    p_two = float(mannwhitneyu(S[arm], S["IND"], alternative="two-sided").pvalue)
    n = int(sum(x < 0 for x in S[arm]))
    if p_more < 0.01 and n <= 5:
        v = "UNIT_SPECIFIC_NEEDED"
    elif n >= 8 and p_two >= 0.05:
        v = "CORRELATION_IRRELEVANT"
    else:
        v = "INTERMEDIATE"
    return dict(neg=n, p_greater_than_IND=p_more, p_two=p_two, verdict=v)


def analyse(out):
    S = {a: [r["S"] for r in rows] for a, rows in out["arms"].items()}
    t = dict(medians={a: float(np.median(v)) for a, v in S.items()},
             neg={a: int(sum(x < 0 for x in v)) for a, v in S.items()},
             clean_rel_median={a: float(np.median([r["clean_rel"] for r in rows])) for a, rows in out["arms"].items()})
    t["gate_replication"] = t["neg"]["IND"] >= 8
    if t["gate_replication"]:
        t["H26_2_LOWRANK"] = verdict(S, "LOWRANK")
        t["H26_3_FULLCOR"] = verdict(S, "FULLCOR")
    else:
        t["H26_2_LOWRANK"] = t["H26_3_FULLCOR"] = "INCONCLUSIVE_NO_REPLICATION"
    return t


def selftest():
    ok = True
    for arm in ARMS[1:]:
        mix = mixing(arm, np.random.default_rng(0))
        e = noise(mix, 200000, np.random.default_rng(1)).numpy()
        var = e.var(0)
        c = np.corrcoef(e.T)
        off = c[~np.eye(WIDTH, dtype=bool)]
        rank = np.linalg.matrix_rank(np.cov(e.T), tol=1e-3)
        print(f"{arm:8s} unit variance {var.min():.3f}-{var.max():.3f} | mean |offdiag corr| {np.abs(off).mean():.3f} | rank {rank}")
        good = np.all(np.abs(var - 1) < 0.02)
        good &= dict(IND=rank == WIDTH and np.abs(off).mean() < 0.01, LOWRANK=rank == RANK,
                     FULLCOR=rank == 1 and np.abs(off).min() > 0.99)[arm]
        ok &= bool(good)
    ref = train("NONE", 0, steps=30, measure_fn=None)
    again = train("NONE", 0, steps=30, measure_fn=None)
    same = all(np.array_equal(ref[k], again[k]) for k in ref)
    print(f"deterministic NONE: {same}")
    ok &= same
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
    ap.add_argument("--out", default=os.path.join("results", "round26_unit_specific.json"))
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
            print(f"{arm:8s} S_med {np.median(Ss):+.3f} neg {sum(v < 0 for v in Ss)}/10 "
                  f"clean_med {np.median([r['clean_rel'] for r in rows]):.5f} {time.time() - t0:.0f}s", flush=True)
        out["tests"] = analyse(out)
        print(json.dumps(out["tests"], indent=1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
