import json
import os
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
SRC = os.path.join(ROOT, "results", "round18c_summary_rerun.json")
OUT = os.path.join(ROOT, "paper", "tables")
os.makedirs(OUT, exist_ok=True)
S = json.load(open(SRC, encoding="utf-8"))
TASK = {"induction_w": "induction", "ioi": "IOI"}
CTRL = {"rot_n": "rotation, norm", "gauss_n": "Gaussian, norm", "rot_d": "rotation, damage", "gauss_d": "Gaussian, damage"}


def f(x):
    return "--" if x is None else f"{x:+.2f}"


def p(x):
    return "--" if x is None else f"{x:.3f}"


def cell_row(size, task, ctrl, c, adjusted):
    ci = c["ci"]
    ci_s = "--" if ci[0] is None else f"[{f(ci[0])}, {f(ci[1])}]"
    pv = c.get("p_holm") if adjusted else c.get("p")
    verdict = c.get("verdict") if adjusted else c.get("verdict_unadjusted")
    return (f"{size} & {TASK[task]} & {CTRL[ctrl]} & {c['n']} & {f(c['median_rho_blocks_mean'])} & "
            f"{f(c['median_rho_blocks_control'])} & {f(c['median_specificity'])} & {ci_s} & {p(pv)} & "
            f"{verdict.lower()} \\\\")


lines = ["\\begin{table}[!htbp]", "\\centering\\small",
         "\\caption{Specificity test at step 143000. $S=\\rho_{\\text{blocks}}(\\text{head})-\\rho_{\\text{blocks}}"
         "(\\text{control})$ per head, median over in-domain heads per run, then median over gated runs; interval: "
         "bootstrap 95\\% CI of the median. Controls are added to the head's own output: a random rotation or "
         "Gaussian draw, rescaled to the head's write norm (norm) or to its readout damage (damage), three draws "
         "each. $p$: one-sided Wilcoxon over runs, Holm over the two primary cells (first two rows), unadjusted "
         "elsewhere.}",
         "\\label{tab:r18c}", "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{lllrrrrcrl}", "\\toprule",
         "Size & Task & Control & $n$ & $\\rho$ head & $\\rho$ control & $S$ & 95\\% CI & $p$ & verdict \\\\",
         "\\midrule"]
for t in ("induction_w", "ioi"):
    lines.append(cell_row("410M", t, "rot_n", S["primary"][f"410m/{t}"], True))
lines.append("\\midrule")
for size in ("410m", "160m"):
    for t in ("induction_w", "ioi"):
        for ctrl in ("rot_n", "gauss_n", "rot_d", "gauss_d"):
            key = f"{size}/{t}/{ctrl}"
            if key in S["secondary"]:
                lines.append(cell_row(size.upper(), t, ctrl, S["secondary"][key], False))
    lines.append("\\midrule")
for size in ("1b", "1.4b"):
    for t in ("induction_w", "ioi"):
        d = S["descriptive"].get(f"{size}/{t}")
        if d:
            lines.append(f"{size.upper()} & {TASK[t]} & rotation, norm & 1 & {f(d['rho_blocks_mean_1'])} & "
                         f"{f(d['rho_blocks_rot_n'])} & {f(d['specificity_rot_n'])} & -- & -- & single run \\\\")
lines += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
open(os.path.join(OUT, "tab_r18c.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

runs = (("", "original"), ("-seed1", "seed 1"), ("-seed2", "seed 2"))
lines = ["\\begin{table}[!htbp]", "\\centering\\small",
         "\\caption{Specificity over training in Pythia-410M (exploratory; three runs). Entries: $S$ against the "
         "norm-matched rotation; in parentheses $\\rho_{\\text{blocks}}$ of the head's own perturbation and of the "
         "control.}",
         "\\label{tab:r18ctime}", "\\begin{tabular}{llrrr}", "\\toprule",
         "Task & Run & step 4000 & step 16000 & step 143000 \\\\", "\\midrule"]
for t in ("ioi", "induction_w"):
    for suf, lab in runs:
        vals = []
        for st in (4000, 16000, 143000):
            d = S["descriptive"].get(f"410m{suf}@{st}/{t}")
            vals.append("--" if d is None else f"{f(d['specificity_rot_n'])} ({f(d['rho_blocks_mean_1'])} / {f(d['rho_blocks_rot_n'])})")
        lines.append(f"{TASK[t]} & {lab} & " + " & ".join(vals) + " \\\\")
    lines.append("\\midrule")
lines[-1] = "\\bottomrule"
lines += ["\\end{tabular}", "\\end{table}"]
open(os.path.join(OUT, "tab_r18c_time.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("written", os.path.join(OUT, "tab_r18c.tex"), os.path.join(OUT, "tab_r18c_time.tex"))
