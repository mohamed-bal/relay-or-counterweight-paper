import argparse
import json
import os

import numpy as np
from scipy import stats

TASKS = ("induction_w", "ioi")
FINAL = 143000
RUNS = [""] + [f"-seed{i}" for i in range(1, 10)]
CONTROLS = ("rot_n", "gauss_n", "rot_d", "gauss_d")
PRIMARY = "rot_n"
MIN_RUNS = 6
STRONG = -0.2
EQUIV = 0.1
BOOT = 2000
SEED = 1803
G4_TOL = 1e-3


def load(path):
    recs, missing = {}, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("record") == "run":
                recs.setdefault((r["repo"], r["step"], r["task"]), r)
            elif r.get("record") in ("missing", "error"):
                missing.append(r)
    return recs, missing


def gated(r):
    g = r["gates"] if r else None
    return bool(r and g["pipeline_pass"] and g["acc_pass"] and g["tail_pass"] and r["in_domain"])


def wil_less(x):
    x = np.asarray(x, float)
    if len(x) == 0 or np.all(x == 0):
        return 1.0
    return float(stats.wilcoxon(x, alternative="less").pvalue)


def holm(ps):
    idx = sorted([i for i, p in enumerate(ps) if p is not None], key=lambda i: ps[i])
    out, run = [None] * len(ps), 0.0
    for k, i in enumerate(idx):
        run = max(run, min(1.0, (len(idx) - k) * ps[i]))
        out[i] = run
    return out


def boot_median(x):
    if len(x) < 2:
        return [None, None]
    rng = np.random.default_rng(SEED)
    x = np.asarray(x, float)
    m = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(BOOT)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def g4(recs, r18_path):
    if not r18_path or not os.path.exists(r18_path):
        return dict(checked=0, note="R18 file not given")
    ref = {}
    with open(r18_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("record") == "run":
                ref.setdefault((r["repo"], r["step"], r["task"]), r)
    n, worst, heads_diff = 0, 0.0, []
    for k, r in recs.items():
        b = ref.get(k)
        if b is None:
            continue
        n += 1
        hb = [h["heads"][0] for h in b["heads"]]
        if r["selected"] != hb:
            heads_diff.append(list(k))
            continue
        for ha, hbb in zip(r["heads"], b["heads"]):
            worst = max(worst, abs(ha["mean"]["1.0"]["rho_blocks"] - hbb["doses"]["1.0"]["rho_blocks"]))
    return dict(checked=n, max_abs_diff=worst, heads_differ=heads_diff, pass_=bool(worst <= G4_TOL and not heads_diff))


def cell(rows, control):
    s = [r["summary"][f"specificity_{control}"] for r in rows]
    out = dict(n=len(rows), specificity=s,
               median_specificity=float(np.median(s)) if s else None,
               median_rho_blocks_mean=float(np.median([r["summary"]["rho_blocks_mean_1"] for r in rows])) if rows else None,
               median_rho_blocks_control=float(np.median([r["summary"][f"rho_blocks_{control}"] for r in rows])) if rows else None,
               median_damage_ratio=float(np.median([r["summary"][f"damage_ratio_{control}"] for r in rows])) if rows else None,
               ci=boot_median(s), p=wil_less(s) if len(s) >= MIN_RUNS else None)
    return out


def verdict(c, p_adj):
    if c["n"] < MIN_RUNS:
        return "INSUFFICIENT"
    lo, hi = c["ci"]
    if p_adj is not None and p_adj < 0.05:
        return "SPECIFIC" if c["median_specificity"] <= STRONG else "PARTIAL"
    if lo is not None and lo >= -EQUIV and hi <= EQUIV:
        return "GENERIC" if c["median_rho_blocks_control"] <= -0.1 else "NO COUNTERWEIGHT IN EITHER"
    return "INCONCLUSIVE"


def analyse(recs, missing, r18=None):
    out = dict(g4=g4(recs, r18), missing=[dict(repo=m["repo"], step=m["step"], error=m.get("error")) for m in missing],
               primary={}, secondary={}, descriptive={})
    rows = {(s, t): [r for r in (recs.get((f"EleutherAI/pythia-{s}{x}", FINAL, t)) for x in RUNS) if gated(r)]
            for s in ("410m", "160m") for t in TASKS}
    cells = [("410m", t) for t in TASKS]
    prim = {t: cell(rows[("410m", t)], PRIMARY) for t in TASKS}
    adj = holm([prim[t]["p"] for t in TASKS])
    for t, pa in zip(TASKS, adj):
        prim[t]["p_holm"] = pa
        prim[t]["verdict"] = verdict(prim[t], pa)
    out["primary"] = {f"410m/{t}": prim[t] for t in TASKS}
    for s, t in [("410m", t) for t in TASKS] + [("160m", t) for t in TASKS]:
        for ctl in CONTROLS:
            if (s, t) in cells and ctl == PRIMARY:
                continue
            c = cell(rows[(s, t)], ctl)
            c["verdict_unadjusted"] = verdict(c, c["p"])
            out["secondary"][f"{s}/{t}/{ctl}"] = c
    for repo in ("EleutherAI/pythia-1b", "EleutherAI/pythia-1.4b"):
        for t in TASKS:
            r = recs.get((repo, FINAL, t))
            out["descriptive"][f"{repo.split('-')[-1]}/{t}"] = (dict(gated=gated(r), **r["summary"]) if r else None)
    for x in RUNS[:3]:
        for st in (4000, 16000, 143000):
            for t in TASKS:
                r = recs.get((f"EleutherAI/pythia-410m{x}", st, t))
                if r:
                    out["descriptive"][f"410m{x}@{st}/{t}"] = dict(gated=gated(r), **r["summary"])
    return out


def synth(effect, n=10):
    rng = np.random.default_rng(int(abs(effect) * 1000) + n)
    recs = {}
    for t in TASKS:
        for x in RUNS[:n]:
            rb = -0.6 + 0.05 * rng.normal()
            rc = rb - effect + 0.05 * rng.normal()
            summ = dict(rho_blocks_mean_1=rb)
            for ctl in CONTROLS:
                summ[f"rho_blocks_{ctl}"] = rc
                summ[f"specificity_{ctl}"] = rb - rc
                summ[f"damage_ratio_{ctl}"] = 1.0
            g = dict(pipeline_pass=True, acc_pass=True, tail_pass=True)
            recs[(f"EleutherAI/pythia-410m{x}", FINAL, t)] = dict(gates=g, in_domain=True, summary=summ)
    return recs


def selftest():
    cases = [(-0.5, 10, "SPECIFIC"), (-0.12, 10, "PARTIAL"), (0.0, 10, "GENERIC"), (-0.5, 5, "INSUFFICIENT")]
    ok = True
    for eff, n, want in cases:
        got = analyse(synth(eff, n), [])["primary"]
        v = [got[k]["verdict"] for k in got]
        good = all(x == want for x in v)
        ok &= good
        print(f"effect {eff:+.2f} n={n}: {v} expected {want}", "ok" if good else "FAIL")
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=os.path.join("results", "round18c_specific.jsonl"))
    ap.add_argument("--r18", default=os.path.join("results", "round18_dose.jsonl"))
    ap.add_argument("--out", default=os.path.join("results", "round18c_summary.json"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    recs, missing = load(a.inp)
    res = analyse(recs, missing, a.r18)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print("G4 reproduction of R18:", res["g4"])
    for k, c in res["primary"].items():
        print(f"PRIMARY {k}: n={c['n']} median S={c['median_specificity']} CI={c['ci']} "
              f"rho_blk mean={c['median_rho_blocks_mean']} rot_n={c['median_rho_blocks_control']} "
              f"p_holm={c['p_holm']} -> {c['verdict']}")
    for k, c in res["secondary"].items():
        print(f"secondary {k}: n={c['n']} median S={c['median_specificity']} p={c['p']} -> {c['verdict_unadjusted']}")
    print("pipeline failures/missing:", len(res["missing"]))


if __name__ == "__main__":
    main()
