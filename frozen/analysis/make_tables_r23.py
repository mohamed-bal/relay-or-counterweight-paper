import json
import sys

import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
d = json.load(open(f"{ROOT}/results/round23_shared.json"))
t = d["tests"]
LABEL = dict(NONE="No noise", DO_SHARED="Dropout, one mask for both paths", DO_INDEP="Dropout, independent masks",
             DO_SKIP="Dropout on the direct path only", DO_DEEP="Dropout on the downstream path only",
             MULT_SHARED="Multiplicative, one draw for both paths", MULT_INDEP="Multiplicative, independent draws")


def fmt_p(p):
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"{p:.3f}"


rows = []
for arm, recs in d["arms"].items():
    S = np.array([r["S"] for r in recs])
    q1, q3 = np.percentile(S, [25, 75])
    p = "--" if arm == "NONE" else fmt_p(t["p_two_vs_NONE"][arm])
    rows.append(f"{LABEL[arm]} & {np.median(S):+.2f} & [{q1:+.2f}, {q3:+.2f}] & {int((S < 0).sum())}/10 & "
                f"{t['clean_rel_median'][arm]:.4f} & {p} \\\\")
fam = " ".join(f"{k}: {fmt_p(v['p_shared_less_than_indep'])} one-sided, verdict {v['verdict'].replace('_', ' ').lower()}."
               for k, v in (("Dropout", t["H23_1_DO"]), ("Multiplicative", t["H23_2_MULT"])))
tex = r"""\begin{table}[t]
\centering
\small
\begin{tabular}{lrcrrr}
\toprule
Arm & median $S$ & IQR & $S<0$ & clean rel.\ MSE & $p$ vs.\ control \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Shared versus independent noise draws for the two paths that read $h_1$ (10 fresh seeds per arm; protocol frozen before the run). $p$: two-sided Mann--Whitney against no noise. Shared against independent: """ + fam + r"""}
\label{tab:r23}
\end{table}
"""
open(f"{ROOT}/paper/tables/tab_r23.tex", "w").write(tex)
print(tex)
