import argparse
import json
import os
import re

import numpy as np
from scipy import stats

TASKS = ("induction_w", "ioi")
FINAL = 143000
CELLS = ["160m", "410m", "1b", "1.4b"]
RUNS = [""] + [f"-seed{i}" for i in range(1, 10)]
SMALL, FULL = "0.03", "1.0"
BOOT = 2000
SEED = 18
PAT = re.compile(r"pythia-([\d.]+[mb])(-seed\d)?$")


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


def wil(x, alt):
    x = np.asarray(x, float)
    if len(x) == 0 or np.all(x == 0):
        return 1.0
    return float(stats.wilcoxon(x, alternative=alt).pvalue)


def holm(ps):
    idx = sorted([i for i, p in enumerate(ps) if p is not None], key=lambda i: ps[i])
    out, run = [None] * len(ps), 0.0
    for k, i in enumerate(idx):
        run = max(run, min(1.0, (len(idx) - k) * ps[i]))
        out[i] = run
    return out


def lam(r):
    s, f = r["summary"][SMALL]["b_blocks"], r["summary"][FULL]["b_blocks"]
    return s / f if (s is not None and f is not None and f < 0) else None


def runs_of(recs, size, task, step=FINAL):
    names = RUNS if size in ("160m", "410m") else [""]
    return [recs.get((f"EleutherAI/pythia-{size}{r}", step, task)) for r in names]


def boot_median(x):
    if len(x) < 2:
        return [None, None]
    rng = np.random.default_rng(SEED)
    x = np.asarray(x, float)
    m = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(BOOT)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def cell(rows):
    rb = [r["summary"][SMALL]["rho_blocks"] for r in rows]
    bb = [r["summary"][SMALL]["b_blocks"] for r in rows]
    lams = [v for v in (lam(r) for r in rows) if v is not None]
    out = dict(n=len(rows), median_rho_blocks_small=float(np.median(rb)) if rb else None,
               median_b_blocks_small=float(np.median(bb)) if bb else None,
               median_rho_blocks_full=float(np.median([r["summary"][FULL]["rho_blocks"] for r in rows])) if rows else None,
               median_b_blocks_full=float(np.median([r["summary"][FULL]["b_blocks"] for r in rows])) if rows else None,
               lambdas=lams, n_lambda=len(lams), median_lambda=float(np.median(lams)) if lams else None,
               median_lambda_ci=boot_median(lams))
    out["p_b_small_less"] = wil(bb, "less") if len(rows) >= 6 else None
    if len(rows) < 6:
        out["h18_1"] = "INSUFFICIENT"
    else:
        out["h18_1"] = "FIRST-ORDER COUNTERWEIGHT" if (out["median_rho_blocks_small"] <= -0.1 and out["p_b_small_less"] < 0.05) else "NOT SHOWN"
    if len(lams) < 6:
        out["h18_2"] = "INSUFFICIENT"
    else:
        m = out["median_lambda"]
        out["h18_2"] = "LINEAR" if 0.5 <= m <= 2 else ("HIGHER-ORDER DOMINATED" if m < 0.5 else "SMALL-DOSE DOMINANT")
    return out


def repro(recs, r17_path):
    if not r17_path or not os.path.exists(r17_path):
        return dict(available=False)
    diffs, heads_mismatch = [], []
    with open(r17_path, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            if o.get("record") != "run":
                continue
            n = recs.get((o["repo"], o["step"], o["task"]))
            if n is None:
                continue
            if [h["heads"] for h in n["heads"]] != [h["heads"] for h in o["heads"]]:
                heads_mismatch.append([o["repo"], o["step"], o["task"]])
                continue
            a, b = n["summary"][FULL]["rho_blocks"], o["summary"]["rho_blocks"]
            if a is not None and b is not None:
                diffs.append(abs(a - b))
    return dict(available=True, n=len(diffs), max_abs_diff=max(diffs) if diffs else None,
                heads_mismatch=heads_mismatch, reproduced=bool(diffs) and max(diffs) <= 1e-3 and not heads_mismatch)


def table(res, recs, path):
    f = lambda v: "--" if v is None else f"{v:+.2f}"
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Dose test at step 143000. Medians over gated runs of run-level medians over selected heads. $b$: centred regression slope of $r_{\text{blocks}}$ on $d$; $\Lambda=b(0.03)/b(1)$ per run (runs with $b(1)<0$).}",
             r"\label{tab:r18}", r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Size & Task & $n$ & $\rho_{\text{blocks}}(0.03)$ & $\rho_{\text{blocks}}(1)$ & $b(0.03)$ & $b(1)$ & median $\Lambda$ \\", r"\midrule"]
    for task in TASKS:
        for size in CELLS:
            c = res[f"{size}/{task}"]
            lines.append(f"{size} & {task} & {c['n']} & {f(c['median_rho_blocks_small'])} & {f(c['median_rho_blocks_full'])} & "
                         f"{f(c['median_b_blocks_small'])} & {f(c['median_b_blocks_full'])} & {f(c['median_lambda'])} \\\\")
        lines.append(r"\midrule" if task != TASKS[-1] else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?", default=os.path.join("results", "round18_dose.jsonl"))
    ap.add_argument("--r17", default=os.path.join("results", "round17_pythia_v2.jsonl"))
    ap.add_argument("--summary", default=os.path.join("results", "round18_summary.json"))
    ap.add_argument("--tables", default=os.path.join("paper", "tables"))
    a = ap.parse_args()
    recs, missing = load(a.input)
    res = {}
    for task in TASKS:
        for size in CELLS:
            res[f"{size}/{task}"] = cell([r for r in runs_of(recs, size, task) if gated(r)])
    prim = [res["410m/ioi"]["p_b_small_less"], res["410m/induction_w"]["p_b_small_less"]]
    adj = holm(prim)
    for key, p in zip(("410m/ioi", "410m/induction_w"), adj):
        res[key]["p_holm"] = p
        if res[key]["h18_1"] == "FIRST-ORDER COUNTERWEIGHT" and (p is None or p >= 0.05):
            res[key]["h18_1"] = "NOT SHOWN"
    traj = {}
    for task in TASKS:
        for st in (4000, 8000, 16000, 32000, 64000, 143000):
            rows = [r for r in runs_of(recs, "410m", task, st)[:3] if gated(r)]
            traj[f"{task}@{st}"] = dict(n=len(rows),
                                         b_small=[r["summary"][SMALL]["b_blocks"] for r in rows],
                                         b_full=[r["summary"][FULL]["b_blocks"] for r in rows],
                                         rho_small=[r["summary"][SMALL]["rho_blocks"] for r in rows],
                                         lam=[lam(r) for r in rows])
    out = dict(n_records=len(recs), missing=missing,
               pipeline_failures=[list(k) for k, r in recs.items() if not r["gates"]["pipeline_pass"]],
               repro_vs_r17=repro(recs, a.r17), cells=res, tier_b=traj,
               primary=dict(h18_1={k: res[k]["h18_1"] for k in ("410m/ioi", "410m/induction_w")},
                            h18_2={k: res[k]["h18_2"] for k in ("410m/ioi", "410m/induction_w")}))
    os.makedirs(os.path.dirname(a.summary) or ".", exist_ok=True)
    with open(a.summary, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    os.makedirs(a.tables, exist_ok=True)
    table(res, recs, os.path.join(a.tables, "tab_r18_dose.tex"))
    print("repro vs R17", out["repro_vs_r17"])
    print("H18.1", out["primary"]["h18_1"])
    print("H18.2", out["primary"]["h18_2"])
    for k, v in res.items():
        print(k, v["n"], v["h18_1"], v["h18_2"], "rho_blk(0.03)", v["median_rho_blocks_small"], "Lambda", v["median_lambda"], v["median_lambda_ci"])
    print("pipeline failures", len(out["pipeline_failures"]), "missing", len(missing))


if __name__ == "__main__":
    main()
