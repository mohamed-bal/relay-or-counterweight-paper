import json
import os

import numpy as np
from scipy.stats import mannwhitneyu

G = "/home/user/genesis"
OUT = f"{G}/paper/tables"
os.makedirs(OUT, exist_ok=True)

r12 = json.load(open(f"{G}/round12_confirm_results.json"))
r13 = json.load(open(f"{G}/round13_mechanism_results.json"))
r14 = [json.loads(l) for l in open(f"{G}/round14_tfm_runs.jsonl")]
r15 = json.load(open(f"{G}/round15_denoise_results.json"))


def fmt(x, d=2):
    return f"{x:+.{d}f}" if x != 0 else f"{0:.{d}f}"


def pval(p):
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return f"${p / 10 ** e:.1f}\\times10^{{{e}}}$"
    return f"{p:.3f}"


def iqr(v):
    return f"[{fmt(np.percentile(v, 25))}, {fmt(np.percentile(v, 75))}]"


def mlp_table(name, arms, data, control, caption, label):
    lines = ["\\begin{table}[t]", "\\centering", "\\small",
             "\\begin{tabular}{lrcrrr}", "\\toprule",
             "Arm & median $S$ & IQR & $S<0$ & clean rel.\\ MSE & $p$ vs.\\ control \\\\", "\\midrule"]
    ctrl = [r["S"] for r in data[control]]
    for key, lab in arms:
        S = [r["S"] for r in data[key]]
        clean = float(np.median([r["clean_rel"] for r in data[key]]))
        p = "--" if key == control else pval(float(mannwhitneyu(S, ctrl, alternative="two-sided").pvalue))
        lines.append(f"{lab} & {fmt(float(np.median(S)))} & {iqr(S)} & {sum(v < 0 for v in S)}/{len(S)} & "
                     f"{clean:.4f} & {p} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{table}"]
    open(f"{OUT}/{name}.tex", "w").write("\n".join(lines) + "\n")


mlp_table("tab_r12", [("NONE", "No noise"), ("DO", "Dropout 0.2 on $h_1$"), ("LN-low", "Label noise $0.25\\,\\sigma_y$"),
                      ("LN-high", "Label noise $0.5\\,\\sigma_y$")], r12["arms"], "NONE",
          "Confirmatory run (10 seeds per arm). $p$: two-sided Mann--Whitney against the no-noise arm.", "tab:r12")
mlp_table("tab_r13", [("NONE", "No noise"), ("DO", "Dropout 0.2 on $h_1$"), ("MULT", "Multiplicative on $h_1$"),
                      ("ADD", "Additive on $h_1$"), ("H2DO", "Dropout 0.2 on $h_2$"), ("INPUT", "Input noise"),
                      ("RELU", "ReLU $h_1$"), ("RELU-L1", "ReLU $h_1$ + L1")], r13["arms"], "NONE",
          "Mechanism run (10 seeds per arm, fresh seeds). $p$: two-sided Mann--Whitney against the no-noise arm.",
          "tab:r13")

arms = (("NONE", "No dropout"), ("DROPHEAD", "DropHead 0.2"), ("RESDO", "Residual dropout 0.1"),
        ("NOLN", "No LayerNorm"))
by = {a: [r for r in r14 if r["arm"] == a] for a, _ in arms}
ctrl = [r["final"]["c_dr_blocks"] for r in by["NONE"]]
lines = ["\\begin{table}[t]", "\\centering", "\\small", "\\begin{tabular}{lrrrrrr}", "\\toprule",
         "Arm & $\\rho$ & $c^{\\mathrm{LN}}_{dr}$ & $c^{\\mathrm{blocks}}_{dr}$ & $\\rho_{\\mathrm{blocks}}$ & "
         "blocks $<0$ & min acc. \\\\", "\\midrule"]
for a, lab in arms:
    f = lambda k: float(np.median([r["final"][k] for r in by[a]]))
    nb = sum(r["final"]["c_dr_blocks"] < 0 for r in by[a])
    lines.append(f"{lab} & {fmt(f('rho'))} & {fmt(f('c_dr_ln'))} & {fmt(f('c_dr_blocks'))} & "
                 f"{fmt(f('rho_blocks'))} & {nb}/{len(by[a])} & {min(r['acc'] for r in by[a]):.3f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Transformers (8 seeds per arm). Entries are medians over seeds of the per-seed median over the "
          "top-4 heads.}", "\\label{tab:r14}", "\\end{table}"]
open(f"{OUT}/tab_r14.tex", "w").write("\n".join(lines) + "\n")

cal = r12["gate0"]["values"]
lines = ["\\begin{table}[h]", "\\centering", "\\small", "\\begin{tabular}{lrrrr}", "\\toprule",
         "Constructed network & $\\alpha=0.25$ & $0.5$ & $0.75$ & $1.0$ \\\\", "\\midrule"]
for key, lab in (("COMP", "Counterweight ($r=-d$)"), ("AMP", "Relay ($r=d$)"), ("NULL", "No pathway")):
    lines.append(lab + " & " + " & ".join(f"{cal[a][key]:+.4f}" for a in ("0.25", "0.5", "0.75", "1.0")) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\caption{Calibration of $\\rho$ on constructed networks across "
          "ablation doses $\\alpha$.}", "\\label{tab:cal}", "\\end{table}"]
open(f"{OUT}/tab_cal.tex", "w").write("\n".join(lines) + "\n")

lines = ["\\begin{table}[h]", "\\centering", "\\small", "\\begin{tabular}{lrrr}", "\\toprule",
         "Arm & seeds with $\\mathrm{Spearman}<0$ & median Spearman & range \\\\", "\\midrule"]
for a, lab in (("NONE", "No noise"), ("DO", "Dropout 0.2"), ("MULT", "Multiplicative")):
    sp = [r["spearman_r2_cdr"] for r in r15[a]]
    lines.append(f"{lab} & {sum(v < 0 for v in sp)}/10 & {fmt(float(np.median(sp)))} & "
                 f"[{fmt(min(sp))}, {fmt(max(sp))}] \\\\")
lines += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Denoising prediction: per-seed rank correlation between $R^2(h_i\\mid h_{-i})$ and $c_{dr,i}$ "
          "over all 16 units.}", "\\label{tab:r15}", "\\end{table}"]
open(f"{OUT}/tab_r15.tex", "w").write("\n".join(lines) + "\n")
print(sorted(os.listdir(OUT)))
