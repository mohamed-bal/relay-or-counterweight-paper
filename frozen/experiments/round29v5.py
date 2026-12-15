import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import sys
import time

import numpy as np
import scipy
import torch

from round12_confirm import calibration, coupling_stats, make_teacher

torch.set_default_dtype(torch.float32)

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL = os.path.join(HERE, "R29_protocol.md")
HASHES = os.path.join(HERE, "R29v5_hashes.json")
HASHED_FILES = ("R29_protocol.md", "round29v5.py", "round12_confirm.py")
D_IN = 8
WIDTH = 16
STEPS = 3200
BATCH = 16
SIGMA = 0.5
LR = 3e-3
BETAS = (0.9, 0.999)
EPS = 1e-8
SEEDS = tuple(range(20, 30))
CHECKPOINTS = (0, 200, 800, 1600, 3200)
FIT_MAX = 0.1
MARGIN = 0.10
FIT_TOL = 0.01
T_TOL = 0.20
DEAD = 1e-3
DIGITS = 12
NOISE_DRAWS = 16
COLLAPSE_SCALE = 1e-8
COLLAPSE_SHARE = 1e-3
SPLIT_TOL32 = 1e-5
SPLIT_TOL64 = 1e-9
DECAY_TOL = 1e-6
IDENTITY_TOL = 1e-9
NOISE_BASE = 29300
REP_BASE = 39300

ACTS = {"tanh": (torch.tanh, np.tanh, lambda z: 1 - np.tanh(z) ** 2),
        "linear": (lambda z: z, lambda z: z, np.ones_like)}


def spec(act, noise, sigma=SIGMA, pen=(), equal=False, wd=0.0, base=NOISE_BASE):
    return dict(act=act, noise=noise, sigma=sigma, pen=pen, equal=equal, wd=wd, base=base)


ARMS = {
    "linear_N": spec("linear", "NONE"),
    "linear_S": spec("linear", "SHARED"),
    "linear_I": spec("linear", "INDEP"),
    "linear_J": spec("linear", "INDEP", sigma=math.sqrt(0.5)),
    "linear_E": spec("linear", "SHARED", equal=True),
    "linear_G": spec("linear", "SHARED", pen=("minus",)),
    "linear_U": spec("linear", "SHARED", pen=("plus",)),
    "linear_P": spec("linear", "NONE", pen=("plus",)),
    "linear_B": spec("linear", "NONE", pen=("plus", "minus")),
    "linear_W": spec("linear", "SHARED", wd=1.0),
    "tanh_N": spec("tanh", "NONE"),
    "tanh_S": spec("tanh", "SHARED"),
    "tanh_I": spec("tanh", "INDEP"),
    "tanh_G": spec("tanh", "SHARED", pen=("minus",)),
    "tanh_U": spec("tanh", "SHARED", pen=("plus",)),
    "tanh_W": spec("tanh", "SHARED", wd=1.0),
}
PILOT_ARMS = {
    "linear_S_rep": spec("linear", "SHARED", base=REP_BASE),
    "tanh_S_rep": spec("tanh", "SHARED", base=REP_BASE),
    "linear_U_rep": spec("linear", "SHARED", pen=("plus",), base=REP_BASE),
}
NOISES = ("NONE", "SHARED", "INDEP")
PENALTIES = ("plus", "minus")


def check_spec(sp):
    if sp["act"] not in ACTS or sp["noise"] not in NOISES or any(p not in PENALTIES for p in sp["pen"]):
        raise ValueError(f"unknown arm specification {sp}")
    if sp["equal"] and sp["act"] != "linear":
        raise ValueError("equal split is defined for the linear branch only")


def branch_gradient(h1, l2, u, act):
    if act == "linear":
        return l2.weight.T @ u
    return ((1 - torch.tanh(l2(h1)) ** 2) * u) @ l2.weight


def penalty(h1, l2, v1, v2, act, pen):
    a, u = v1.weight[0], v2.weight[0]
    g = branch_gradient(h1, l2, u, act)

    def q(z):
        return ((h1 * z) ** 2).sum(1).mean() * SIGMA ** 2

    total = 0.0
    for p in pen:
        total = total + (q(a + g) if p == "plus" else q(a - g))
    return total


def snapshot(l1, l2, v1, v2):
    return {k: v.detach().numpy().astype(np.float64).copy() for k, v in
            dict(W1=l1.weight, b1=l1.bias, W2=l2.weight, b2=l2.bias, a1=v1.weight[0], c1=v1.bias,
                 a2=v2.weight[0], c2=v2.bias).items()}


def first_batch_output(l1, l2, v1, v2, f, xb):
    with torch.no_grad():
        h1 = torch.tanh(l1(xb))
        return (v1(h1) + v2(f(l2(h1)))).double().numpy().ravel()


def train(sp, s, steps=STEPS, checkpoints=CHECKPOINTS, sigma=None, log=None):
    check_spec(sp)
    sigma = sp["sigma"] if sigma is None else sigma
    teacher = make_teacher()
    gd = np.random.default_rng(29100 + s)
    gn = np.random.default_rng(sp["base"] + s)
    xtr = gd.normal(size=(4096, D_IN)).astype(np.float32)
    ytr = teacher(xtr)
    torch.manual_seed(29000 + s)
    l1 = torch.nn.Linear(D_IN, WIDTH)
    l2 = torch.nn.Linear(WIDTH, WIDTH)
    v1 = torch.nn.Linear(WIDTH, 1)
    v2 = torch.nn.Linear(WIDTH, 1)
    groups = [dict(params=list(l1.parameters()), weight_decay=0.0),
              dict(params=[p for m in (l2, v1, v2) for p in m.parameters()], weight_decay=sp["wd"])]
    opt = torch.optim.AdamW(groups, LR, betas=BETAS, eps=EPS)
    f = ACTS[sp["act"]][0]
    meta = dict(decay={n: (0.0 if m is l1 else sp["wd"]) for m, pre in ((l1, "l1"), (l2, "l2"), (v1, "v1"), (v2, "v2"))
                       for n in (pre + ".weight", pre + ".bias")})
    xt = torch.tensor(xtr)
    yt = torch.tensor(ytr)[:, None]
    if sp["equal"]:
        probe = np.random.default_rng(29100 + s)
        probe.normal(size=(4096, D_IN))
        xb = xt[torch.tensor(probe.integers(0, 4096, BATCH))]
        before = first_batch_output(l1, l2, v1, v2, f, xb)
        with torch.no_grad():
            u, W, a = v2.weight[0], l2.weight, v1.weight[0]
            d0 = a - W.T @ u
            W.add_(torch.outer(u, d0) / (2 * (u @ u)))
            a.sub_(d0 / 2)
        meta["equal_split_err"] = float(np.max(np.abs(first_batch_output(l1, l2, v1, v2, f, xb) - before)))
    snaps = {}
    for step in range(steps):
        if step in checkpoints:
            snaps[step] = snapshot(l1, l2, v1, v2)
        idx = torch.tensor(gd.integers(0, 4096, BATCH))
        h1 = torch.tanh(l1(xt[idx]))
        hd = hb = h1
        draws = []
        if sp["noise"] == "SHARED":
            e = gn.normal(size=(BATCH, WIDTH))
            draws.append(e)
            hd = hb = h1 * (1 + sigma * torch.tensor(e.astype(np.float32)))
        elif sp["noise"] == "INDEP":
            e1 = gn.normal(size=(BATCH, WIDTH))
            e2 = gn.normal(size=(BATCH, WIDTH))
            draws += [e1, e2]
            hd = h1 * (1 + sigma * torch.tensor(e1.astype(np.float32)))
            hb = h1 * (1 + sigma * torch.tensor(e2.astype(np.float32)))
        if log is not None and step < 4:
            log.append(dict(step=step, idx=idx.numpy().copy(), draws=[d.copy() for d in draws]))
        loss = ((v1(hd) + v2(f(l2(hb))) - yt[idx]) ** 2).mean()
        if sp["pen"]:
            loss = loss + penalty(h1, l2, v1, v2, sp["act"], sp["pen"])
        opt.zero_grad()
        loss.backward()
        opt.step()
    if steps in checkpoints:
        snaps[steps] = snapshot(l1, l2, v1, v2)
    return snaps, meta


def rnd(x):
    return round(float(x), DIGITS)


def ratio(num, den):
    return float(num / den) if den > 0 else None


def evaluate(act, wt, s, full=False):
    f, df = ACTS[act][1], ACTS[act][2]
    teacher = make_teacher()
    W1, b1, W2, b2 = wt["W1"], wt["b1"], wt["W2"], wt["b2"]
    a, u, c1, c2 = wt["a1"], wt["a2"], float(wt["c1"][0]), float(wt["c2"][0])

    def h1f(x):
        return np.tanh(x @ W1.T + b1)

    def bf(h):
        return f(h @ W2.T + b2) @ u + c2

    g = np.random.default_rng(14300 + s)
    xs, xm, xe = (g.normal(size=(n, D_IN)).astype(np.float32).astype(np.float64) for n in (4000, 8000, 8000))
    hs = h1f(xs)
    frozen = np.mean(((hs.mean(0) - hs) * a) ** 2, axis=0)
    mu = h1f(xm).mean(0)
    h = h1f(xe)
    z = h @ W2.T + b2
    fz = f(z)
    d = (mu - h) * a
    r = np.stack([(f(z + (mu[i] - h[:, i])[:, None] * W2[:, i]) - fz) @ u for i in range(WIDTH)], 1)
    A = float(np.mean(np.sum(d * d, 1)))
    B2 = float(np.mean(np.sum(r * r, 1)))
    X = float(np.mean(np.sum(d * r, 1)))
    grad = (df(z) * u) @ W2
    T = float(np.mean(np.sum((h * (a + grad)) ** 2, 1)))
    D = float(np.mean(np.sum((h * (a - grad)) ** 2, 1)))
    vy = float(teacher(xe.astype(np.float32)).astype(np.float64).var())
    if act == "linear":
        v = W2.T @ u
        rho = np.where(np.abs(v) < DEAD * np.abs(a), 0.0, np.sign(v * a))
    else:
        rho = np.array([coupling_stats(d[:, i], r[:, i])["rho"] for i in range(WIDTH)])
    fw = float(np.sum(frozen))
    xh = np.random.default_rng(29500 + s).normal(size=(8000, D_IN))
    yh = teacher(xh.astype(np.float32)).astype(np.float64)
    hh = h1f(xh)
    fit = float(np.mean((hh @ a + c1 + bf(hh) - yh) ** 2) / yh.var())
    tot = A + B2
    out = dict(C=ratio(-2 * X, tot), K=ratio(A - np.mean(np.sum((d + r) ** 2, 1)), A), T=T, D=D,
               A=A, B2=B2, X=X, H=float(np.mean(np.sum(h * h, 1))), var_y=vy,
               collapse=not (tot / vy > COLLAPSE_SCALE and tot > 0 and min(A, B2) / tot > COLLAPSE_SHARE),
               S_weighted=ratio(float(np.sum(rho * frozen)), fw), fit=fit,
               sign_neg=int(np.sum(rho < 0)), sign_zero=int(np.sum(rho == 0)), sign_pos=int(np.sum(rho > 0)),
               dead_frozen_share=ratio(float(np.sum(frozen[rho == 0])), fw),
               norm_a=float(np.linalg.norm(a)), norm_u=float(np.linalg.norm(u)), norm_W2=float(np.linalg.norm(W2)),
               norm_b2=float(np.linalg.norm(b2)), norm_gbar=float(np.linalg.norm(grad.mean(0))),
               norm_sum=float(np.linalg.norm(a + grad.mean(0))), norm_diff=float(np.linalg.norm(a - grad.mean(0))),
               c1=c1, c2=c2, sat=float(np.mean(np.abs(np.tanh(z)) > 0.9)) if act == "tanh" else None)
    if full:
        out["rho_units"] = rho.tolist()
        out["damage_frozen"] = frozen.tolist()
        out.update(noisy_loss(act, wt, hh, yh, s))
    return out


def noisy_loss(act, wt, hh, yh, s):
    f = ACTS[act][1]
    a, u, W2, b2 = wt["a1"], wt["a2"], wt["W2"], wt["b2"]
    c1, c2 = float(wt["c1"][0]), float(wt["c2"][0])
    g = np.random.default_rng(91000 + s)
    vy = float(yh.var())
    shared, indep, contrast, err = [], [], [], 0.0
    for _ in range(NOISE_DRAWS):
        e1 = g.normal(size=hh.shape)
        e2 = g.normal(size=hh.shape)
        h1, h2 = hh * (1 + SIGMA * e1), hh * (1 + SIGMA * e2)
        D1, D2 = h1 @ a + c1, h2 @ a + c1
        B1, B2 = f(h1 @ W2.T + b2) @ u + c2, f(h2 @ W2.T + b2) @ u + c2
        matched = ((D1 + B1 - yh) ** 2 + (D2 + B2 - yh) ** 2) / 2
        crossed = ((D1 + B2 - yh) ** 2 + (D2 + B1 - yh) ** 2) / 2
        prod = (D1 - D2) * (B1 - B2)
        err = max(err, float(np.max(np.abs(matched - crossed - prod) / (1 + np.abs(matched) + np.abs(crossed)))))
        shared.append(float(np.mean(matched)))
        indep.append(float(np.mean(crossed)))
        contrast.append(float(np.mean(prod)))
    return dict(noisy_shared=float(np.mean(shared)) / vy, noisy_indep=float(np.mean(indep)) / vy,
                noisy_contrast=float(np.mean(contrast)) / vy, identity_err=err)


def run_one(job):
    name, s, pilot = job
    torch.set_num_threads(1)
    sp = {**ARMS, **PILOT_ARMS}[name] if pilot else ARMS[name]
    t0 = time.time()
    snaps, meta = train(sp, s)
    rec = dict(arm=name, seed=s, steps={str(k): evaluate(sp["act"], w, s) for k, w in snaps.items() if k != STEPS},
               final=evaluate(sp["act"], snaps[STEPS], s, full=True), meta=meta)
    rec["steps"][str(STEPS)] = {k: v for k, v in rec["final"].items() if k not in ("rho_units", "damage_frozen")}
    rec["seconds"] = time.time() - t0
    return rec


def finite(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_)) and math.isfinite(float(x))


SCALARS = ("T", "D", "A", "B2", "X", "H", "var_y", "fit", "norm_a", "norm_u", "norm_W2", "norm_b2", "norm_gbar",
           "norm_sum", "norm_diff", "c1", "c2", "noisy_shared", "noisy_indep", "noisy_contrast", "identity_err")
OPTIONAL = ("C", "K", "S_weighted", "dead_frozen_share", "sat")


def record_problems(rec, arms, seeds):
    p = []
    if rec.get("arm") not in arms:
        p.append("unknown arm")
    if rec.get("seed") not in seeds:
        p.append("unexpected seed")
    fin = rec.get("final")
    if not isinstance(fin, dict):
        return p + ["no final record"]
    for k in SCALARS:
        if not finite(fin.get(k)):
            p.append(f"{k} not finite")
    for k in OPTIONAL:
        if k not in fin or (fin[k] is not None and not finite(fin[k])):
            p.append(f"{k} invalid")
    if p:
        return p
    for k in ("T", "D", "A", "B2", "H", "var_y"):
        if fin[k] < 0:
            p.append(f"{k} negative")
    if not 0 <= fin["fit"] <= FIT_MAX:
        p.append("fit outside [0, 0.1]")
    if fin["C"] is not None and abs(fin["C"]) > 1 + 1e-9:
        p.append("C outside [-1, 1]")
    if fin["identity_err"] > IDENTITY_TOL:
        p.append("matched-minus-crossed identity failed")
    if fin["sign_neg"] + fin["sign_zero"] + fin["sign_pos"] != WIDTH:
        p.append("sign histogram does not sum to width")
    for k in ("rho_units", "damage_frozen"):
        v = fin.get(k)
        if not isinstance(v, list) or len(v) != WIDTH or not all(finite(x) for x in v):
            p.append(f"{k} malformed")
    if not p:
        if any(abs(x) > 1 + 1e-12 for x in fin["rho_units"]):
            p.append("rho outside [-1, 1]")
        if any(x < 0 for x in fin["damage_frozen"]):
            p.append("negative frozen damage")
    if set(rec.get("steps", {})) != {str(c) for c in CHECKPOINTS}:
        p.append("trajectory checkpoints missing")
    m = rec.get("meta", {})
    if "equal_split_err" in m and not (finite(m["equal_split_err"]) and m["equal_split_err"] < SPLIT_TOL32):
        p.append("equal split changed the first-minibatch output")
    if any(w != (0.0 if n.startswith("l1") else (ARMS.get(rec.get("arm")) or PILOT_ARMS.get(rec.get("arm"), {})).get("wd"))
           for n, w in m.get("decay", {}).items()):
        p.append("decay groups differ from the specification")
    return p


def validate(records, arms, seeds):
    out = {a: dict(valid=False, problems=[], records={}) for a in arms}
    for rec in records:
        a = rec.get("arm")
        if a not in out:
            continue
        s = rec.get("seed")
        if s in out[a]["records"]:
            out[a]["problems"].append(f"duplicate seed {s}")
            continue
        p = record_problems(rec, arms, seeds)
        if p:
            out[a]["problems"].append(f"seed {s}: " + "; ".join(p))
        out[a]["records"][s] = rec
    for a, v in out.items():
        missing = [s for s in seeds if s not in v["records"]]
        if missing:
            v["problems"].append(f"missing seeds {missing}")
        v["valid"] = not v["problems"]
    return out


def L(cx, cy):
    return rnd(rnd(cx) - rnd(cy)) > MARGIN and rnd(cy) < -MARGIN


def fits(F, pairs):
    return all(abs(rnd(F[x]["fit"]) - rnd(F[y]["fit"])) <= FIT_TOL for x, y in pairs)


ROWS = (
    ("H29_1", ("linear_S", "linear_I", "linear_J"), (("linear_S", "linear_I"), ("linear_S", "linear_J")),
     lambda F: L(F["linear_S"]["C"], F["linear_I"]["C"]) and L(F["linear_S"]["C"], F["linear_J"]["C"])),
    ("H29_2a", ("linear_P", "linear_B"), (("linear_P", "linear_B"),),
     lambda F: L(F["linear_P"]["C"], F["linear_B"]["C"]) and rnd(F["linear_B"]["D"]) < rnd(F["linear_P"]["D"]) / 2),
    ("H29_2b", ("linear_S", "linear_E"), (("linear_S", "linear_E"),),
     lambda F: L(F["linear_S"]["C"], F["linear_E"]["C"]) and rnd(F["linear_E"]["D"]) < rnd(F["linear_S"]["D"])
     and rnd(F["linear_S"]["T"]) > 0 and abs(rnd(F["linear_E"]["T"]) / rnd(F["linear_S"]["T"]) - 1) <= T_TOL),
    ("H29_2c", ("linear_S", "linear_G", "linear_U"), (("linear_S", "linear_G"), ("linear_U", "linear_G")),
     lambda F: L(F["linear_S"]["C"], F["linear_G"]["C"]) and L(F["linear_U"]["C"], F["linear_G"]["C"])
     and rnd(F["linear_U"]["C"]) > rnd(rnd(F["linear_S"]["C"]) - MARGIN) and rnd(F["linear_G"]["D"]) < rnd(F["linear_S"]["D"]) / 2),
    ("H29_2d", ("tanh_S", "tanh_G", "tanh_U"), (("tanh_S", "tanh_G"), ("tanh_U", "tanh_G")),
     lambda F: L(F["tanh_S"]["C"], F["tanh_G"]["C"]) and L(F["tanh_U"]["C"], F["tanh_G"]["C"])
     and rnd(F["tanh_U"]["C"]) > rnd(rnd(F["tanh_S"]["C"]) - MARGIN) and rnd(F["tanh_G"]["D"]) < rnd(F["tanh_S"]["D"]) / 2),
    ("H29_3", ("linear_S",), (),
     lambda F: rnd(F["linear_S"]["C"]) > 0 and rnd(F["linear_S"]["S_weighted"]) < 0),
    ("H29_4", ("linear_S",), (),
     lambda F: rnd(F["linear_S"]["K"]) > 0),
)
NEEDS = {"H29_1": ("C",), "H29_2a": ("C", "D"), "H29_2b": ("C", "D", "T"), "H29_2c": ("C", "D"), "H29_2d": ("C", "D"),
         "H29_3": ("C", "S_weighted"), "H29_4": ("K",)}


def verdict(n):
    return "SUPPORTED" if n >= 9 else "INTERMEDIATE" if n >= 6 else "NOT_SUPPORTED"


def analyse(V, seeds):
    tests = {}
    going = True
    for key, arms, pairs, event in ROWS:
        bad = [a for a in arms if not V[a]["valid"]]
        row = dict(arms=list(arms))
        if bad:
            row.update(verdict="INCONCLUSIVE_GATE", blocked_arms=bad)
        else:
            hits, joint, blocked, fit_fail = [], [], [], []
            for s in seeds:
                F = {a: V[a]["records"][s]["final"] for a in arms}
                if any(F[a]["collapse"] for a in arms) or any(F[a][k] is None for a in arms for k in NEEDS[key]):
                    blocked.append(s)
                    continue
                e = bool(event(F))
                fo = fits(F, pairs)
                if e:
                    hits.append(s)
                    if fo:
                        joint.append(s)
                if not fo:
                    fit_fail.append(s)
            row.update(count=len(hits), seeds_passing=hits, path_collapse_or_undefined=blocked,
                       verdict=verdict(len(hits)))
            if pairs:
                row.update(joint_fit_count=len(joint), fit_failed_seeds=fit_fail,
                           fit_label=("FIT_COMPARABLE" if len(joint) >= 9 else "FIT_UNRESOLVED") if row["verdict"] == "SUPPORTED" else None,
                           fit_differences={f"{x}-{y}": [V[x]["records"][s]["final"]["fit"] - V[y]["records"][s]["final"]["fit"] for s in seeds]
                                            for x, y in pairs})
        row["status"] = "CONFIRMATORY" if going else "EXPLORATORY"
        going = going and row["verdict"] == "SUPPORTED"
        tests[key] = row
    tests["fit_held_mechanism"] = all(tests[k]["verdict"] == "SUPPORTED" and tests[k].get("fit_label") == "FIT_COMPARABLE"
                                      for k in ("H29_2a", "H29_2b"))
    return tests


def describe(V, seeds):
    d = {}
    for a, v in V.items():
        recs = [v["records"][s] for s in seeds if s in v["records"]]
        if not recs:
            continue
        med = {}
        for k in ("C", "K", "T", "D", "A", "B2", "H", "S_weighted", "fit", "sat", "noisy_shared", "noisy_indep", "noisy_contrast",
                  "norm_a", "norm_gbar", "norm_sum", "norm_diff"):
            vals = [r["final"][k] for r in recs if finite(r["final"].get(k))]
            med[k] = float(np.median(vals)) if vals else None
        med["n_C_pos"] = int(sum(r["final"]["C"] is not None and r["final"]["C"] > 0 for r in recs))
        med["n_K_pos"] = int(sum(r["final"]["K"] is not None and r["final"]["K"] > 0 for r in recs))
        med["n_S_neg"] = int(sum(r["final"]["S_weighted"] is not None and r["final"]["S_weighted"] < 0 for r in recs))
        med["n_collapse"] = int(sum(r["final"]["collapse"] for r in recs))
        med["trajectory_C"] = {c: float(np.median([r["steps"][str(c)]["C"] for r in recs if finite(r["steps"][str(c)].get("C"))] or [np.nan]))
                               for c in CHECKPOINTS}
        d[a] = med
    return d


def strip(o):
    if isinstance(o, dict):
        return {str(k): strip(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, np.ndarray):
        return strip(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        if not math.isfinite(float(o)):
            raise ValueError("non-finite value reached serialisation")
        return float(o)
    return o


def write_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(strip(obj), fh, indent=1, allow_nan=False)
    with open(tmp) as fh:
        json.load(fh)
    os.replace(tmp, path)


def planted(kind, rng):
    t = rng.normal(size=WIDTH)
    W1 = rng.normal(size=(WIDTH, D_IN)) * 0.5
    b1 = rng.normal(size=WIDTH) * 0.1
    u = rng.normal(size=WIDTH)
    if kind == "relay_twin":
        a, g = t / 2, t / 2
    elif kind == "antisymmetric":
        a, g = 1.5 * t, -0.5 * t
    elif kind == "silent":
        a, g, u = t, np.zeros(WIDTH), np.zeros(WIDTH)
    else:
        a, g = t, -3 * t
    P = np.eye(WIDTH) - np.outer(u, u) / (u @ u) if u @ u > 0 else np.eye(WIDTH)
    W2 = (np.outer(u, g) / (u @ u) if u @ u > 0 else 0) + P @ rng.normal(size=(WIDTH, WIDTH))
    return dict(W1=W1, b1=b1, W2=W2, b2=rng.normal(size=WIDTH) * 0.1, a1=a, c1=np.array([0.1]), a2=u, c2=np.array([-0.2]))


def fixture_records(seeds, modify=None, k=10):
    good = dict(linear_S=dict(C=0.3, D=1.0, T=1.0, K=0.1, S_weighted=-0.3), linear_I=dict(C=-0.5), linear_J=dict(C=-0.5),
                linear_E=dict(C=-0.5, D=0.5, T=1.05), linear_G=dict(C=-0.5, D=0.1), linear_U=dict(C=0.3),
                linear_P=dict(C=0.3, D=1.0), linear_B=dict(C=-0.5, D=0.1), tanh_S=dict(C=0.3, D=1.0), tanh_G=dict(C=-0.5, D=0.1),
                tanh_U=dict(C=0.3))
    base = dict(C=0.0, K=-1.0, T=1.0, D=1.0, A=1.0, B2=1.0, X=0.0, H=1.0, var_y=1.0, collapse=False, S_weighted=0.3, fit=0.02,
                sign_neg=0, sign_zero=0, sign_pos=WIDTH, dead_frozen_share=0.0, norm_a=1.0, norm_u=1.0, norm_W2=1.0, norm_b2=1.0,
                norm_gbar=1.0, norm_sum=1.0, norm_diff=1.0, c1=0.0, c2=0.0, sat=None, noisy_shared=0.1, noisy_indep=0.1,
                noisy_contrast=0.0, identity_err=0.0, rho_units=[1.0] * WIDTH, damage_frozen=[1.0] * WIDTH)
    recs = []
    for a in ARMS:
        for j, s in enumerate(seeds):
            fin = dict(base, **(good.get(a, {}) if j < k else {}))
            if modify:
                fin = modify(a, j, fin)
            recs.append(dict(arm=a, seed=s, final=fin, steps={str(c): {} for c in CHECKPOINTS},
                             meta=dict(decay={n: (0.0 if n.startswith("l1") else ARMS[a]["wd"])
                                              for n in ("l1.weight", "l1.bias", "l2.weight", "l2.bias", "v1.weight", "v1.bias", "v2.weight", "v2.bias")})))
    return recs


def selftest():
    ok = True
    torch.set_num_threads(1)

    def report(name, good):
        nonlocal ok
        print(f"{'PASS' if good else 'FAIL'}  {name}", flush=True)
        ok &= bool(good)

    cal, cal_ok = calibration()
    report("gate 0 calibration", cal_ok)
    a1, _ = train(ARMS["tanh_G"], 999, steps=30, checkpoints=(30,))
    a2, _ = train(ARMS["tanh_G"], 999, steps=30, checkpoints=(30,))
    report("deterministic training", all(np.array_equal(a1[30][k], a2[30][k]) for k in a1[30]))
    base, _ = train(ARMS["linear_N"], 999, steps=40, checkpoints=(40,))
    same = all(np.array_equal(base[40][k], w[40][k]) for k in base[40]
               for w in [train(ARMS[n], 999, steps=40, checkpoints=(40,), sigma=0.0)[0] for n in ("linear_S", "linear_I", "linear_J")])
    report("sigma 0 reduces S, I and J to N exactly", same)
    try:
        train(spec("linear", "SHARD"), 999, steps=1)
        report("unknown noise label is rejected", False)
    except ValueError:
        report("unknown noise label is rejected", True)
    logs = {}
    for n in ARMS:
        logs[n] = []
        train(ARMS[n], 999, steps=4, checkpoints=(), log=logs[n])
    ref = np.random.default_rng(NOISE_BASE + 999)
    stream = [ref.normal(size=(BATCH, WIDTH)) for _ in range(8)]
    good = all(np.array_equal(logs[n][k]["idx"], logs["linear_N"][k]["idx"]) for n in ARMS for k in range(4))
    for n, sp in ARMS.items():
        for k in range(4):
            dr = logs[n][k]["draws"]
            if sp["noise"] == "SHARED":
                good &= len(dr) == 1 and np.array_equal(dr[0], stream[k])
            elif sp["noise"] == "INDEP":
                good &= len(dr) == 2 and np.array_equal(dr[0], stream[2 * k]) and np.array_equal(dr[1], stream[2 * k + 1])
            else:
                good &= len(dr) == 0
    report("noise replay: data stream common to all arms, shared stream identical in S E G U W, INDEP stream sequential", good)
    sS, mS = train(ARMS["linear_S"], 998, steps=1, checkpoints=(0, 1))
    sW, mW = train(ARMS["linear_W"], 998, steps=1, checkpoints=(0, 1))
    good = all(np.array_equal(sS[0][k], sW[0][k]) for k in sS[0])
    for k in sS[1]:
        diff = sW[1][k] - sS[1][k]
        good &= np.array_equal(diff, np.zeros_like(diff)) if k in ("W1", "b1") else float(np.max(np.abs(diff + LR * 1.0 * sS[0][k]))) < DECAY_TOL
    report("one-step decay on every tensor: W1 and b1 untouched, W2 b2 a1 c1 a2 c2 shrink by lr*wd", good)
    good = all(all(w == (0.0 if nm.startswith("l1") else ARMS[n]["wd"]) for nm, w in train(ARMS[n], 998, steps=0, checkpoints=())[1]["decay"].items())
               for n in ARMS)
    report("decay groups match the specification in every arm", good)
    rng = np.random.default_rng(5)
    a, W, u, b = rng.normal(size=WIDTH), rng.normal(size=(WIDTH, WIDTH)), rng.normal(size=WIDTH), rng.normal(size=WIDTH)
    h = rng.normal(size=(200, WIDTH))
    d0 = a - W.T @ u
    W2 = W + np.outer(u, d0) / (2 * (u @ u))
    a2 = a - d0 / 2
    outs = lambda aa, WW, hh: hh @ aa + (hh @ WW.T + b) @ u
    good = np.max(np.abs((a2 + W2.T @ u) - (a + W.T @ u))) < SPLIT_TOL64
    good &= np.max(np.abs(a2 - W2.T @ u)) < SPLIT_TOL64
    good &= np.max(np.abs(W2.T @ u - (W.T @ u + d0 / 2))) < SPLIT_TOL64
    good &= np.max(np.abs(outs(a2, W2, h) - outs(a, W, h))) < SPLIT_TOL64
    for i in range(WIDTH):
        ha = h.copy()
        ha[:, i] = h[:, i].mean()
        good &= np.max(np.abs(outs(a2, W2, ha) - outs(a, W, ha))) < SPLIT_TOL64
    report("float64 equal split: total kept, difference zero, product update, output and every ablation unchanged (< 1e-9)", good)
    errs = [train(ARMS["linear_E"], s, steps=0, checkpoints=())[1]["equal_split_err"] for s in (997, 998, 999)]
    report(f"float32 equal split on actual initialisations, first minibatch (max {max(errs):.2e} < 1e-5)", max(errs) < SPLIT_TOL32)
    s0, _ = train(ARMS["linear_E"], 999, steps=0, checkpoints=(0,))
    report("equal split makes a1 equal W2^T a2 at update 0", float(np.max(np.abs(s0[0]["a1"] - s0[0]["W2"].T @ s0[0]["a2"]))) < SPLIT_TOL32)
    torch.manual_seed(4)
    l2 = torch.nn.Linear(WIDTH, WIDTH).double()
    v1 = torch.nn.Linear(WIDTH, 1).double()
    v2 = torch.nn.Linear(WIDTH, 1).double()
    h1 = torch.tanh(torch.randn(32, WIDTH, dtype=torch.float64))
    good = True
    for act in ACTS:
        fz = ACTS[act][0]
        g = branch_gradient(h1, l2, v2.weight[0], act)
        hv = h1.clone().requires_grad_(True)
        jac = torch.autograd.grad(v2(fz(l2(hv))).sum(), hv)[0]
        good &= float(torch.max(torch.abs((g if g.dim() == 2 else g.expand_as(jac)) - jac)).detach()) < 1e-10
        a_, u_ = v1.weight[0], v2.weight[0]
        ex = {p: float((((h1 * (a_ + g if p == "plus" else a_ - g)) ** 2).sum(1).mean() * SIGMA ** 2).detach()) for p in PENALTIES}
        good &= abs(float(penalty(h1, l2, v1, v2, act, ("plus", "minus")).detach()) - ex["plus"] - ex["minus"]) < 1e-10
    report("branch gradient equals autograd Jacobian; Q+ and Q- match their definitions (float64)", good)
    good = True
    for kind, want in (("relay_twin", dict(C=-1.0, K=-3.0, sign=1)), ("antisymmetric", dict(C=0.6, K=None, sign=-1)),
                       ("minus3", dict(C=0.6, K=-3.0, sign=-1))):
        m = evaluate("linear", planted(kind, np.random.default_rng(11)), 999, full=True)
        good &= abs(m["C"] - want["C"]) < 1e-9 and (want["K"] is None or abs(m["K"] - want["K"]) < 1e-9) and not m["collapse"]
        good &= all(x == want["sign"] for x in m["rho_units"]) and abs(m["S_weighted"] - want["sign"]) < 1e-12
    m = evaluate("linear", planted("silent", np.random.default_rng(11)), 999, full=True)
    good &= m["collapse"] and m["B2"] == 0.0
    wt = planted("silent", np.random.default_rng(12))
    m = evaluate("tanh", wt, 999, full=True)
    good &= m["collapse"]
    report("planted controls: relay twin C=-1 K=-3, antisymmetric split C=+0.6, r=-3d C=+0.6 K=-3, silent branch collapses", good)
    snaps, _ = train(ARMS["linear_S"], 999, steps=400, checkpoints=(400,))
    wt = snaps[400]
    f = ACTS["linear"][1]
    rng = np.random.default_rng(14300 + 999)
    xs, xm, xe = (rng.normal(size=(n, D_IN)).astype(np.float32).astype(np.float64) for n in (4000, 8000, 8000))
    h = np.tanh(xe @ wt["W1"].T + wt["b1"])
    mu = np.tanh(xm @ wt["W1"].T + wt["b1"]).mean(0)
    z = h @ wt["W2"].T + wt["b2"]
    emp = [coupling_stats((mu[i] - h[:, i]) * wt["a1"][i], (f(z + (mu[i] - h[:, i])[:, None] * wt["W2"][:, i]) - f(z)) @ wt["a2"])["rho"]
           for i in range(WIDTH)]
    m = evaluate("linear", wt, 999, full=True)
    report("linear dead-zone signs equal empirical correlations on a trained network", np.allclose(emp, m["rho_units"]))
    report(f"matched-minus-crossed identity on trained linear weights (err {m['identity_err']:.1e})", m["identity_err"] < IDENTITY_TOL)
    snaps, _ = train(ARMS["tanh_S"], 999, steps=400, checkpoints=(400,))
    m = evaluate("tanh", snaps[400], 999, full=True)
    report(f"matched-minus-crossed identity on trained tanh weights (err {m['identity_err']:.1e})", m["identity_err"] < IDENTITY_TOL)
    seeds = SEEDS
    good = True
    order = [k for k, *_ in ROWS]
    for k, want in ((10, "SUPPORTED"), (7, "INTERMEDIATE"), (5, "NOT_SUPPORTED")):
        t = analyse(validate(fixture_records(seeds, k=k), ARMS, seeds), seeds)
        good &= t["H29_1"]["verdict"] == want and t["H29_1"]["status"] == "CONFIRMATORY"
        good &= all(t[r]["status"] == ("CONFIRMATORY" if want == "SUPPORTED" else "EXPLORATORY") for r in order[1:])
    fails = {"H29_1": ("linear_I", "C", 0.3), "H29_2a": ("linear_B", "C", 0.3), "H29_2b": ("linear_E", "C", 0.3),
             "H29_2c": ("linear_G", "C", 0.3), "H29_2d": ("tanh_G", "C", 0.3), "H29_3": ("linear_S", "S_weighted", 0.3),
             "H29_4": ("linear_S", "K", -1.0)}
    for i, r in enumerate(order):
        arm, key, val = fails[r]
        for k, want in ((10, "SUPPORTED"), (7, "INTERMEDIATE"), (5, "NOT_SUPPORTED")):
            mod = (lambda arm, key, val, k: lambda a, j, fin: dict(fin, **{key: val}) if a == arm and j >= k else fin)(arm, key, val, k)
            t = analyse(validate(fixture_records(seeds, modify=mod), ARMS, seeds), seeds)
            good &= t[r]["verdict"] == want and t[r]["status"] == "CONFIRMATORY"
            good &= all(t[q]["verdict"] == "SUPPORTED" for q in order[:i])
            good &= all(t[q]["status"] == ("CONFIRMATORY" if want == "SUPPORTED" else "EXPLORATORY") for q in order[i + 1:])
        mod = (lambda arm: lambda a, j, fin: dict(fin, fit=float("nan")) if a == arm and j == 0 else fin)(ROWS[i][1][-1])
        t = analyse(validate(fixture_records(seeds, modify=mod), ARMS, seeds), seeds)
        good &= t[r]["verdict"] == "INCONCLUSIVE_GATE" and all(t[q]["status"] == "EXPLORATORY" for q in order[i + 1:])
    report("every row reaches SUPPORTED, INTERMEDIATE, NOT_SUPPORTED and INCONCLUSIVE_GATE; the sequence stops at the first non-SUPPORTED", good)
    good = True
    t = analyse(validate(fixture_records(seeds, modify=lambda a, j, fin: dict(fin, collapse=True) if a == "linear_G" and j == 3 else fin), ARMS, seeds), seeds)
    good &= t["H29_2c"]["count"] == 9 and t["H29_2c"]["path_collapse_or_undefined"] == [seeds[3]] and t["H29_1"]["count"] == 10
    t = analyse(validate(fixture_records(seeds, modify=lambda a, j, fin: dict(fin, C=-0.05) if a == "linear_S" else
                                         dict(fin, C=-0.15) if a == "linear_I" else fin), ARMS, seeds), seeds)
    good &= t["H29_1"]["count"] == 0
    t = analyse(validate(fixture_records(seeds, modify=lambda a, j, fin: dict(fin, C=0.0) if a == "linear_I" else fin), ARMS, seeds), seeds)
    good &= t["H29_1"]["count"] == 0
    t = analyse(validate(fixture_records(seeds, modify=lambda a, j, fin: dict(fin, fit=0.04) if a == "linear_J" and j < 2 else fin), ARMS, seeds), seeds)
    good &= t["H29_1"]["verdict"] == "SUPPORTED" and t["H29_1"]["fit_label"] == "FIT_UNRESOLVED" and t["H29_1"]["joint_fit_count"] == 8
    t = analyse(validate(fixture_records(seeds), ARMS, seeds), seeds)
    good &= t["H29_1"]["fit_label"] == "FIT_COMPARABLE" and t["fit_held_mechanism"]
    report("path collapse blocks one seed visibly; a tie at the 0.10 margin fails; a zero comparator fails; fit labels", good)
    good = True
    recs = fixture_records(seeds)
    V = validate(recs + [recs[0]], ARMS, seeds)
    good &= not V["linear_N"]["valid"]
    for bad in (dict(C=2.0), dict(fit=-0.01), dict(fit=0.2), dict(A=-1.0), dict(rho_units=[1.0] * 15), dict(S_weighted=float("inf")),
                dict(identity_err=1e-3)):
        V = validate([dict(r, final=dict(r["final"], **bad)) if r["arm"] == "linear_S" and r["seed"] == seeds[0] else r for r in recs], ARMS, seeds)
        good &= not V["linear_S"]["valid"] and all(V[a]["valid"] for a in ARMS if a != "linear_S")
    V = validate([r for r in recs if not (r["arm"] == "tanh_U" and r["seed"] == seeds[4])], ARMS, seeds)
    good &= not V["tanh_U"]["valid"]
    V = validate([dict(r, seed=99) if r["arm"] == "tanh_I" and r["seed"] == seeds[0] else r for r in recs], ARMS, seeds)
    good &= not V["tanh_I"]["valid"]
    try:
        strip(dict(x=float("nan")))
        good = False
    except ValueError:
        pass
    json.dumps(strip(dict(t=analyse(validate(recs, ARMS, seeds), seeds), b=np.bool_(True), y=(1.0, 2), z=np.arange(3))), allow_nan=False)
    report("schema validation: duplicates, missing and unexpected seeds, ranges, shapes, non-finite values; strict JSON", good)
    print("SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return ok


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def environment():
    return dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__,
                torch_threads=1, omp=os.environ.get("OMP_NUM_THREADS"), platform=platform.platform())


def run(arms, seeds, pilot, out_path, procs):
    t0 = time.time()
    cal, cal_ok = calibration()
    out = dict(environment=environment(), seeds=list(seeds), pilot=pilot,
               hashes={n: sha(os.path.join(HERE, n)) for n in HASHED_FILES if os.path.exists(os.path.join(HERE, n))},
               gate0=dict(passed=cal_ok, values=cal))
    st = selftest()
    out["selftest_passed"] = st
    if not (cal_ok and st):
        out["tests"] = {k: dict(verdict="INCONCLUSIVE_GATE", reason="gate 0 or selftest failed") for k, *_ in ROWS}
        write_json(out, out_path)
        return out
    jobs = [(a, s, pilot) for a in arms for s in seeds]
    with mp.get_context("fork").Pool(procs) as pool:
        records = []
        for rec in pool.imap(run_one, jobs, 1):
            records.append(rec)
            if rec["seed"] == seeds[-1]:
                print(f"{rec['arm']:14s} done {time.time() - t0:.0f}s", flush=True)
    V = validate(records, list(arms), seeds)
    out["validation"] = {a: dict(valid=v["valid"], problems=v["problems"]) for a, v in V.items()}
    out["records"] = records
    if all(a in arms for a in ARMS):
        out["tests"] = analyse(V, seeds)
    out["describe"] = describe(V, seeds)
    out["seconds"] = time.time() - t0
    write_json(out, out_path)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--pilot", type=str, default=None)
    ap.add_argument("--arms", type=str, default=None)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--out", type=str, default=None)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.run:
        expected = json.load(open(HASHES))
        actual = {n: sha(os.path.join(HERE, n)) for n in HASHED_FILES}
        if expected != actual:
            print("hash mismatch", json.dumps(dict(expected=expected, actual=actual), indent=1))
            sys.exit(2)
        out = run(tuple(ARMS), SEEDS, False, a.out or os.path.join(HERE, "results", "round29v5.json"), a.procs)
    elif a.pilot:
        lo, hi = (int(x) for x in a.pilot.split("-"))
        seeds = tuple(range(lo, hi + 1))
        if set(seeds) & set(SEEDS):
            print("pilot seeds overlap the confirmatory seeds")
            sys.exit(2)
        arms = tuple(a.arms.split(",")) if a.arms else tuple(ARMS) + tuple(PILOT_ARMS)
        out = run(arms, seeds, True, a.out or os.path.join(HERE, "results", f"pilot_r29v5_{lo}_{hi}.json"), a.procs)
    else:
        ap.print_help()
        return
    print(json.dumps(strip(dict(tests=out.get("tests"), validation=out.get("validation"))), indent=1))


if __name__ == "__main__":
    main()
