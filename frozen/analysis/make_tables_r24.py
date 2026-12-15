import json
import sys

import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
rows = [json.loads(line) for line in open(f"{ROOT}/results/round24_shared_tfm.jsonl")]
runs = [r for r in rows if r["record"] == "run"]
t = next(r for r in rows if r["record"] == "tests")
LABEL = dict(NONE="No dropout", DH_SHARED="DropHead, one mask for every reader",
             DH_SPLIT="DropHead, direct readout split from later sublayers", DH_INDEP="DropHead, one mask per reader")


def fmt_p(p):
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"{p:.3f}"


lines = []
for arm in LABEL:
    fin = [r["final"] for r in runs if r["arm"] == arm]
    blk = np.array([f["c_dr_blocks"] for f in fin])
    p = "--" if arm in ("NONE", "DH_SHARED") else fmt_p(t[f"p_shared_less_{arm.split('_')[1].lower()}"])
    lines.append(f"{LABEL[arm]} & {np.median(blk):+.2f} & {int((blk < 0).sum())}/10 & "
                 f"{np.median([f['rho_blocks'] for f in fin]):+.2f} & {np.median([f['c_dr_ln'] for f in fin]):+.2f} & "
                 f"{np.median([f['rho'] for f in fin]):+.2f} & {p} \\\\")
tex = r"""\begin{table}[t]
\centering
\small
\begin{tabular}{lrrrrrr}
\toprule
Arm & $c^{\text{blocks}}_{dr}$ & $<0$ & $\rho_{\text{blocks}}$ & $c^{\text{LN}}_{dr}$ & $\rho$ & $p$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{Shared versus split DropHead in 3-layer transformers (10 fresh seeds per arm; protocol frozen before the run; medians over seeds). $p$: one-sided Mann--Whitney that one shared mask gives a lower $c^{\text{blocks}}_{dr}$ than the arm in the row. One shared mask against no dropout: $p=""" + f"{t['p_less_vs_NONE']['DH_SHARED']:.3f}" + r"""$.}
\label{tab:r24}
\end{table}
"""
open(f"{ROOT}/paper/tables/tab_r24.tex", "w").write(tex)
print(tex)
