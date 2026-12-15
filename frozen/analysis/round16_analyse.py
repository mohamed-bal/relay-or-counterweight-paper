import json
import os

import numpy as np
from scipy.stats import mannwhitneyu

G = "/home/user/genesis"
rows = [json.loads(l) for l in open(f"{G}/round16_runs.jsonl")]
cells = ("S3", "S6", "M3", "M6")
by = {c: sorted([r for r in rows if r["cell"] == c], key=lambda r: r["seed"]) for c in cells}


def col(c, k):
    return [r["final"][k] for r in by[c]]


def less(a, b, k):
    return float(mannwhitneyu(col(a, k), col(b, k), alternative="less").pvalue)


def two(a, b, k):
    return float(mannwhitneyu(col(a, k), col(b, k), alternative="two-sided").pvalue)


res = dict(n={c: len(by[c]) for c in cells}, acc={c: [r["acc"] for r in by[c]] for c in cells},
           gate_max=max(r["final"]["bookkeeping_max"] for r in rows))
for k in ("rho", "rho_blocks", "c_dr", "c_dr_ln", "c_dr_blocks"):
    res[k] = {c: col(c, k) for c in cells}
    res[k + "_median"] = {c: float(np.median(col(c, k))) for c in cells}
res["U1_p"] = less("S6", "S3", "c_dr_blocks")
res["U2_p"] = less("M3", "S3", "c_dr_blocks")
res["U1"] = bool(res["U1_p"] < 0.05)
res["U2"] = bool(res["U2_p"] < 0.05)
res["U3_cells"] = [c for c in cells if sum(v < 0 for v in col(c, "c_dr_blocks")) >= 4
                   and np.median(col(c, "rho_blocks")) < 0]
res["U3"] = bool(res["U3_cells"])
res["exploratory"] = dict(
    rho_blocks_S6_vs_S3_two_sided=two("S6", "S3", "rho_blocks"),
    rho_blocks_M6_vs_M3_two_sided=two("M6", "M3", "rho_blocks"),
    c_dr_ln_M3_vs_S3_two_sided=two("M3", "S3", "c_dr_ln"),
    rho_M3_vs_S3_two_sided=two("M3", "S3", "rho"),
)
json.dump(res, open(f"{G}/round16_results.json", "w"), indent=1, default=float)
print(json.dumps({k: res[k] for k in ("n", "gate_max", "rho_median", "rho_blocks_median", "c_dr_ln_median",
                                       "c_dr_blocks_median", "U1_p", "U2_p", "U1", "U2", "U3", "exploratory")},
                 indent=1))


def fmt(x):
    return f"{x:+.2f}" if abs(x) >= 0.005 else "0.00"


labels = {"S3": "3 layers, one task", "S6": "6 layers, one task", "M3": "3 layers, three tasks",
          "M6": "6 layers, three tasks"}
lines = ["\\begin{table}[t]", "\\centering", "\\small", "\\begin{tabular}{lrrrrrr}", "\\toprule",
         "Cell & $\\rho$ & $c^{\\mathrm{LN}}_{dr}$ & $c^{\\mathrm{blocks}}_{dr}$ & $\\rho_{\\mathrm{blocks}}$ & "
         "$\\rho_{\\mathrm{blocks}}>0$ & min acc. \\\\", "\\midrule"]
for c in cells:
    lines.append(f"{labels[c]} & {fmt(res['rho_median'][c])} & {fmt(res['c_dr_ln_median'][c])} & "
                 f"{fmt(res['c_dr_blocks_median'][c])} & {fmt(res['rho_blocks_median'][c])} & "
                 f"{sum(v > 0 for v in col(c, 'rho_blocks'))}/{len(by[c])} & {min(res['acc'][c]):.3f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Depth and task diversity without dropout (five seeds per cell). Medians over seeds of the "
          "per-seed median over the top-4 heads.}", "\\label{tab:r16}", "\\end{table}"]
os.makedirs(f"{G}/paper/tables", exist_ok=True)
open(f"{G}/paper/tables/tab_r16.tex", "w").write("\n".join(lines) + "\n")
print("table ok")
