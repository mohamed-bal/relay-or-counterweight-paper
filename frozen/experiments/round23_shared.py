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

PROTOCOL = "R23_protocol.md"
D_IN = 8
WIDTH = 16
STEPS = 3200
BATCH = 16
N_SEEDS = 10
CHECKPOINTS = (0, 200, 400, 800, 1600, 3200)
ARMS = ("NONE", "DO_SHARED", "DO_INDEP", "DO_SKIP", "DO_DEEP", "MULT_SHARED", "MULT_INDEP")
P_DROP = 0.2
SIGMA = 0.5


def noise_factor(kind, shape, gm, gn, rate):
    if kind == "DO":
        return torch.tensor((gm.random(shape) >= rate).astype(np.float32) / (1 - rate))
    return 1 + torch.tensor(gn.normal(size=shape).astype(np.float32) * SIGMA * (rate / P_DROP))


def branch_inputs(arm, h1, gm, gn, rate):
    if arm == "NONE" or rate == 0:
        return h1, h1
    kind, mode = arm.split("_")
    if mode == "SHARED":
        f = noise_factor(kind, h1.shape, gm, gn, rate)
        return h1 * f, h1 * f
    if mode == "INDEP":
        f_skip = noise_factor(kind, h1.shape, gm, gn, rate)
        f_deep = noise_factor(kind, h1.shape, gm, gn, rate)
        return h1 * f_skip, h1 * f_deep
    f = noise_factor(kind, h1.shape, gm, gn, rate)
    if mode == "SKIP":
        return h1 * f, h1
    return h1, h1 * f


def train(arm, s, steps=STEPS, rate=P_DROP, checkpoints=CHECKPOINTS, measure_fn=measure):
    teacher = make_teacher()
    gd = np.random.default_rng(23100 + s)
    gm = np.random.default_rng(23200 + s)
    gn = np.random.default_rng(23300 + s)
    xtr = gd.normal(size=(4096, D_IN)).astype(np.float32)
    ytr = teacher(xtr)
    torch.manual_seed(23000 + s)
    l1 = torch.nn.Linear(D_IN, WIDTH)
    l2 = torch.nn.Linear(WIDTH, WIDTH)
    v1 = torch.nn.Linear(WIDTH, 1)
    v2 = torch.nn.Linear(WIDTH, 1)
    opt = torch.optim.Adam([p for m in (l1, l2, v1, v2) for p in m.parameters()], 3e-3)
    xt = torch.tensor(xtr)
    yt = torch.tensor(ytr)[:, None]
    traj = {}
    for step in range(steps + 1):
        if step in checkpoints and measure_fn is not None:
            traj[step] = measure_fn(snapshot(l1, l2, v1, v2), teacher, 100 + s, "NONE")[0]
        if step == steps:
            break
        idx = torch.tensor(gd.integers(0, 4096, BATCH))
        xb, yb = xt[idx], yt[idx]
        h1 = torch.tanh(l1(xb))
        h_skip, h_deep = branch_inputs(arm, h1, gm, gn, rate)
        loss = ((v1(h_skip) + v2(torch.tanh(l2(h_deep))) - yb) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    wt = snapshot(l1, l2, v1, v2)
    if measure_fn is None:
        return wt
    hfull = np.tanh(xtr @ wt["W1"].T + wt["b1"])
    pred = hfull @ wt["a1"] + wt["c1"] + np.tanh(hfull @ wt["W2"].T + wt["b2"]) @ wt["a2"] + wt["c2"]
    clean = float(np.mean((pred - ytr) ** 2) / ytr.var())
    S = measure_fn(wt, teacher, 100 + s, "NONE")[0]
    return dict(seed=s, S=S, clean_rel=clean, traj=traj, a1_norm=float(np.linalg.norm(wt["a1"])))


def family_verdict(S, kind):
    sh, ind = S[f"{kind}_SHARED"], S[f"{kind}_INDEP"]
    n_sh, n_ind = sum(v < 0 for v in sh), sum(v < 0 for v in ind)
    p_less = float(mannwhitneyu(sh, ind, alternative="less").pvalue)
    p_two = float(mannwhitneyu(sh, ind, alternative="two-sided").pvalue)
    if n_sh < 8:
        verdict = "INCONCLUSIVE_NO_REPLICATION"
    elif p_less < 0.01 and n_ind <= 5:
        verdict = "SHARING_NECESSARY"
    elif n_ind >= 8 and p_two >= 0.05:
        verdict = "SHARING_NOT_NECESSARY"
    else:
        verdict = "INTERMEDIATE"
    return dict(neg_shared=n_sh, neg_indep=n_ind, p_shared_less_than_indep=p_less, p_two=p_two, verdict=verdict)


def analyse(out):
    S = {a: [r["S"] for r in rows] for a, rows in out["arms"].items()}
    t = dict(medians={a: float(np.median(v)) for a, v in S.items()},
             neg={a: int(sum(x < 0 for x in v)) for a, v in S.items()},
             p_two_vs_NONE={a: float(mannwhitneyu(S[a], S["NONE"], alternative="two-sided").pvalue)
                            for a in S if a != "NONE"},
             clean_rel_median={a: float(np.median([r["clean_rel"] for r in rows])) for a, rows in out["arms"].items()})
    t["H23_1_DO"] = family_verdict(S, "DO")
    t["H23_2_MULT"] = family_verdict(S, "MULT")
    return t


def selftest():
    ok = True
    ref = train("NONE", 0, steps=40, rate=0.0, measure_fn=None)
    for arm in ARMS[1:]:
        w = train(arm, 0, steps=40, rate=0.0, measure_fn=None)
        same = all(np.array_equal(ref[k], w[k]) for k in ref)
        print(f"rate 0 {arm:12s} identical to NONE: {same}")
        ok &= same
    h = torch.ones(2000, WIDTH)
    for arm in ARMS[1:]:
        gm, gn = np.random.default_rng(1), np.random.default_rng(2)
        a, b = branch_inputs(arm, h, gm, gn, P_DROP)
        kind, mode = arm.split("_")
        shared = bool(torch.equal(a, b))
        skip_clean = bool(torch.equal(a, h))
        deep_clean = bool(torch.equal(b, h))
        m, v = float(b.mean() if mode != "SKIP" else a.mean()), float(b.var() if mode != "SKIP" else a.var())
        expect = dict(SHARED=(True, False, False), INDEP=(False, False, False),
                      SKIP=(False, False, True), DEEP=(False, True, False))[mode]
        good = (shared, skip_clean, deep_clean) == expect and abs(m - 1) < 0.02 and abs(v - 0.25) < 0.02
        if mode == "INDEP":
            corr = float(np.corrcoef(a.numpy().ravel(), b.numpy().ravel())[0, 1])
            good &= abs(corr) < 0.02
        print(f"{arm:12s} shared={shared} skip_clean={skip_clean} deep_clean={deep_clean} mean={m:.3f} var={v:.3f} ok={good}")
        ok &= good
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
    ap.add_argument("--out", default=os.path.join("results", "round23_shared.json"))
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
            print(f"{arm:12s} S_med {np.median(Ss):+.3f} neg {sum(v < 0 for v in Ss)}/10 "
                  f"clean_med {np.median([r['clean_rel'] for r in rows]):.5f} {time.time() - t0:.0f}s", flush=True)
        out["tests"] = analyse(out)
        print(json.dumps(out["tests"], indent=1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
