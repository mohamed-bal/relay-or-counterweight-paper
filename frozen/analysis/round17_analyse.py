import argparse
import json
import math
import os
import re

import numpy as np
from scipy import stats

SIZES = ["14m", "31m", "70m", "160m", "410m"]
RUNS = [""] + [f"-seed{i}" for i in range(1, 10)]
TASKS = ("induction_w", "ioi")
FINAL = 143000
PERM = 10000
SEED = 17
PAT = re.compile(r"pythia-([\d.]+[mb])(-seed(\d))?$")


def load(paths):
    recs = {}
    header = None
    missing = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("record") == "header" and header is None:
                    header = r
                elif r.get("record") == "run":
                    recs.setdefault((r["repo"], r["step"], r["task"]), r)
                elif r.get("record") in ("missing", "error"):
                    missing.append(r)
    return header, recs, missing


def size_of(repo):
    m = PAT.search(repo)
    return (m.group(1), m.group(2) or "") if m else (None, None)


def gated(r):
    return bool(r and r["gates"]["pipeline_pass"] and r["gates"]["acc_pass"] and r["gates"].get("tail_pass", True)
                and r["summary"]["in_domain"])


def wilcoxon(x, alt):
    x = np.asarray(x, float)
    if len(x) == 0 or np.all(x == 0):
        return 1.0
    return float(stats.wilcoxon(x, alternative=alt).pvalue)


def classify(rows):
    rb = [r["summary"]["rho_blocks"] for r in rows]
    cb = [r["summary"]["c_dr_blocks"] for r in rows]
    out = dict(n=len(rows), median_rho_blocks=float(np.median(rb)) if rb else None,
               median_c_dr_blocks=float(np.median(cb)) if cb else None)
    if len(rows) < 6:
        out["verdict"] = "INSUFFICIENT"
        return out
    mrb, mcb = out["median_rho_blocks"], out["median_c_dr_blocks"]
    p_rb_lo, p_rb_hi = wilcoxon(rb, "less"), wilcoxon(rb, "greater")
    p_cb_lo, p_cb_hi = wilcoxon(cb, "less"), wilcoxon(cb, "greater")
    out.update(p_rho_blocks_less=p_rb_lo, p_rho_blocks_greater=p_rb_hi, p_c_blocks_less=p_cb_lo,
               p_c_blocks_greater=p_cb_hi)
    if mrb <= -0.1 and p_rb_lo < 0.05:
        v = "PER-EXAMPLE COUNTERWEIGHT"
    elif mrb >= 0.1 and p_rb_hi < 0.05:
        v = "PER-EXAMPLE RELAY"
    elif abs(mrb) < 0.1 and mcb < 0 and p_cb_lo < 0.05:
        v = "MEAN-SHIFT COUNTERWEIGHT"
    elif abs(mrb) < 0.1 and mcb > 0 and p_cb_hi < 0.05:
        v = "MEAN-SHIFT RELAY"
    else:
        v = "INCONCLUSIVE"
    out["verdict"] = v
    return out


def spearman_perm(x, y, alt="less"):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 4 or len(set(x)) < 2:
        return None, None
    rho = float(stats.spearmanr(x, y).statistic)
    rng = np.random.default_rng(SEED)
    null = np.array([stats.spearmanr(x, rng.permutation(y)).statistic for _ in range(PERM)])
    p = float((np.sum(null <= rho) + 1) / (PERM + 1)) if alt == "less" else float((np.sum(null >= rho) + 1) / (PERM + 1))
    return rho, p


def holm(ps):
    idx = [i for i, p in enumerate(ps) if p is not None]
    order = sorted(idx, key=lambda i: ps[i])
    adj = [None] * len(ps)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - k) * ps[i]))
        adj[i] = run
    return adj


def final_runs(recs, size, task):
    return [recs.get((f"EleutherAI/pythia-{size}{r}", FINAL, task)) for r in RUNS]


def h1(recs):
    out = {}
    for size in ("160m", "410m", "1.4b", "1b"):
        r = recs.get((f"EleutherAI/pythia-{size}", FINAL, "ioi"))
        if r is None:
            continue
        j = r["joint"]
        out[size] = dict(gated=bool(r["gates"]["pipeline_pass"] and r["gates"]["acc_pass"]), heads=j["heads"],
                         comp_mean=j["comp_mean"], comp_ci=j["comp_ci"], share_ln=j["share_ln"],
                         accuracy=r["gates"]["accuracy"])
    need = all(s in out and out[s]["gated"] for s in ("160m", "410m"))
    if not need:
        out["verdict"] = "INSUFFICIENT"
    else:
        ok = all(out[s]["comp_ci"][0] is not None and out[s]["comp_ci"][0] > 0 for s in ("160m", "410m"))
        ok = ok and out["410m"]["share_ln"] is not None and out["410m"]["share_ln"] < 0.25
        out["verdict"] = "REPLICATED" if ok else "NOT REPLICATED"
    return out


def h2(recs):
    out = {}
    for task in TASKS:
        for size in SIZES:
            rows = [r for r in final_runs(recs, size, task) if gated(r)]
            out[f"{size}/{task}"] = classify(rows)
    out["primary"] = dict(cell="410m/ioi", predicted="PER-EXAMPLE COUNTERWEIGHT", observed=out["410m/ioi"]["verdict"])
    out["primary"]["supported"] = out["primary"]["observed"] == out["primary"]["predicted"]
    return out


def h3(recs):
    res, ps = {}, []
    for task in TASKS:
        x, y = [], []
        for size in SIZES:
            for r in final_runs(recs, size, task):
                if gated(r):
                    x.append(math.log10(r["params"]))
                    y.append(r["summary"]["rho_blocks"])
        rho, p = spearman_perm(x, y)
        res[task] = dict(n=len(x), spearman=rho, p_one_sided=p)
        ps.append(p)
    for task, a in zip(TASKS, holm(ps)):
        res[task]["p_holm"] = a
        res[task]["supported"] = a is not None and a < 0.05
    for task in TASKS:
        em = None
        for i, size in enumerate(SIZES):
            ok = True
            for s2 in SIZES[i:]:
                rows = [r for r in final_runs(recs, s2, task) if gated(r)]
                neg = sum(r["summary"]["rho_blocks"] < 0 for r in rows)
                ok &= len(rows) >= 8 and neg >= 8
            if ok:
                em = size
                break
        res[task]["emergence_size"] = em
    return res


def h4(recs, steps):
    res = {}
    for task in TASKS:
        traj = []
        for size in ("160m", "410m"):
            for run in RUNS[:3]:
                repo = f"EleutherAI/pythia-{size}{run}"
                series = [(st, recs.get((repo, st, task))) for st in steps if st > 0]
                series = [(st, r) for st, r in series if gated(r)]
                fin = recs.get((repo, FINAL, task))
                row = dict(repo=repo, gated_steps=[st for st, _ in series])
                if gated(fin) and series and series[0][0] != FINAL:
                    e = series[0][1]["summary"]["rho_blocks"]
                    f = fin["summary"]["rho_blocks"]
                    row.update(earliest=series[0][0], rho_blocks_earliest=e, rho_blocks_final=f,
                               ta=bool(f < e), tb=bool(e > 0))
                traj.append(row)
        ev = [t for t in traj if "ta" in t]
        out = dict(trajectories=traj, n_evaluable=len(ev))
        for k in ("ta", "tb"):
            s = sum(t[k] for t in ev)
            if len(ev) == 6:
                v = "SUPPORTED" if s >= 5 else "NOT SUPPORTED"
            elif len(ev) >= 4:
                v = "SUPPORTED" if s == len(ev) else "NOT SUPPORTED"
            else:
                v = "INSUFFICIENT"
            out[k] = dict(successes=s, verdict=v)
        res[task] = out
    return res


def h5(recs):
    res, ps = {}, []
    for task in TASKS:
        x, y = [], []
        for size in SIZES:
            for r in final_runs(recs, size, task):
                if gated(r) and r["summary"]["share_ln"] is not None:
                    x.append(math.log10(r["params"]))
                    y.append(r["summary"]["share_ln"])
        rho, p = spearman_perm(x, y)
        res[task] = dict(n=len(x), spearman=rho, p_one_sided=p)
        ps.append(p)
    for task, a in zip(TASKS, holm(ps)):
        res[task]["p_holm"] = a
        res[task]["supported"] = a is not None and a < 0.05
    return res


def fmt(v, nd=2):
    if v is None:
        return "--"
    if isinstance(v, float):
        return f"{v:+.{nd}f}"
    return str(v)


def table_size(recs, path):
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Pythia final checkpoints (step 143000). Medians over gated runs of the run-level medians over selected heads. $n$: gated runs of 10 (1 for 1B and 1.4B). comp: joint top-3 mean compensation of the original run.}",
             r"\label{tab:r17size}", r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r"Size & Task & $n$ & $\rho$ & $\rho_{\text{LN}}$ & $\rho_{\text{blocks}}$ & $c^{\text{blocks}}_{dr}$ & LN share & comp \\",
             r"\midrule"]
    for task in TASKS:
        for size in SIZES + ["1b", "1.4b"]:
            rows = [r for r in final_runs(recs, size, task) if gated(r)] if size in SIZES else \
                [r for r in [recs.get((f"EleutherAI/pythia-{size}", FINAL, task))] if gated(r)]
            orig = recs.get((f"EleutherAI/pythia-{size}", FINAL, task))
            med = lambda k: float(np.median([r["summary"][k] for r in rows if r["summary"][k] is not None])) \
                if any(r["summary"][k] is not None for r in rows) else None
            comp = orig["joint"]["comp_mean"] if orig and orig["gates"]["pipeline_pass"] and orig["gates"]["acc_pass"] else None
            lines.append(f"{size} & {task} & {len(rows)} & {fmt(med('rho'))} & {fmt(med('rho_ln'))} & "
                         f"{fmt(med('rho_blocks'))} & {fmt(med('c_dr_blocks'))} & {fmt(med('share_ln'))} & {fmt(comp)} \\\\")
        lines.append(r"\midrule" if task != TASKS[-1] else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def table_time(recs, steps, path):
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Training trajectories (original run, seeds 1 and 2). Medians over gated runs; $n$ gated runs of 3.}",
             r"\label{tab:r17time}", r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Size & Task & Step & $n$ & $\rho_{\text{blocks}}$ & $c^{\text{blocks}}_{dr}$ & comp \\", r"\midrule"]
    for size in ("160m", "410m"):
        for task in TASKS:
            for st in steps:
                rs = [recs.get((f"EleutherAI/pythia-{size}{r}", st, task)) for r in RUNS[:3]]
                g = [r for r in rs if gated(r)]
                m = lambda f: float(np.median([f(r) for r in g if f(r) is not None])) if g else None
                lines.append(f"{size} & {task} & {st} & {len(g)} & {fmt(m(lambda r: r['summary']['rho_blocks']))} & "
                             f"{fmt(m(lambda r: r['summary']['c_dr_blocks']))} & {fmt(m(lambda r: r['joint']['comp_mean']))} \\\\")
        lines.append(r"\midrule" if size != "410m" else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="*", default=[os.path.join("results", "round17_pythia_v2.jsonl")])
    ap.add_argument("--summary", default=os.path.join("results", "round17_summary.json"))
    ap.add_argument("--tables", default=os.path.join("paper", "tables"))
    a = ap.parse_args()
    header, recs, missing = load(a.inputs)
    steps = [0, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000]
    out = dict(header=header, n_records=len(recs), missing=missing,
               pipeline_failures=[[k[0], k[1], k[2]] for k, r in recs.items() if not r["gates"]["pipeline_pass"]],
               dropout_config=sorted({(r["repo"], r.get("hidden_dropout"), r.get("attention_dropout")) for r in recs.values()}),
               H17_1=h1(recs), H17_2=h2(recs), H17_3=h3(recs), H17_4=h4(recs, steps), H17_5=h5(recs))
    os.makedirs(os.path.dirname(a.summary) or ".", exist_ok=True)
    with open(a.summary, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    os.makedirs(a.tables, exist_ok=True)
    table_size(recs, os.path.join(a.tables, "tab_r17_size.tex"))
    table_time(recs, steps, os.path.join(a.tables, "tab_r17_time.tex"))
    print("H17.1", out["H17_1"].get("verdict"))
    print("H17.2", out["H17_2"]["primary"])
    for t in TASKS:
        print("H17.3", t, out["H17_3"][t])
        print("H17.4", t, {k: out["H17_4"][t][k] for k in ("n_evaluable", "ta", "tb")})
        print("H17.5", t, out["H17_5"][t])
    print("pipeline failures", len(out["pipeline_failures"]), "missing/errors", len(missing))


if __name__ == "__main__":
    main()
