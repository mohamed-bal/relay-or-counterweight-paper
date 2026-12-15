import json
import sys

import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{ROOT}/paper/tables"


def load(name):
    return json.load(open(f"{ROOT}/results/{name}", encoding="utf-8"))


def stat(rows, key):
    v = np.array([r[key] for r in rows])
    return f"{np.median(v):+.2f} ({int((v < 0).sum())})"


SEL = [
    ("selection_reanalysis_r13.json", "NONE", "No noise (R13)"),
    ("selection_reanalysis_r13.json", "DO", "Dropout on $h_1$ (R13)"),
    ("selection_reanalysis_r13.json", "MULT", "Multiplicative noise on $h_1$ (R13)"),
    ("selection_reanalysis_r13.json", "ADD", "Additive noise on $h_1$ (R13)"),
    ("selection_reanalysis_r13.json", "INPUT", "Input noise (R13)"),
    ("selection_reanalysis_r13.json", "H2DO", "Dropout on $h_2$ (R13)"),
    ("selection_reanalysis_r23.json", "DO_SHARED", "Dropout, one draw for both paths (R23)"),
    ("selection_reanalysis_r23.json", "DO_INDEP", "Dropout, one draw per path (R23)"),
    ("selection_reanalysis_r23.json", "MULT_SHARED", "Multiplicative, one draw (R23)"),
    ("selection_reanalysis_r23.json", "MULT_INDEP", "Multiplicative, one draw per path (R23)"),
    ("selection_reanalysis_r25.json", "WN_W1", "Weight noise on $W_1$ (R25)"),
    ("selection_reanalysis_r25.json", "WN_W2", "Weight noise on $W_2$ (R25)"),
    ("round26_selection_check.json", "IND", "Unit-specific noise (R26)"),
    ("round26_selection_check.json", "LOWRANK", "Rank-2 shared noise (R26)"),
    ("round26_selection_check.json", "FULLCOR", "Rank-1 shared noise (R26)"),
]


def selection_table():
    lines = []
    for f, arm, label in SEL:
        rows = load(f)[arm]
        c = "S_all_weighted" if "S_all_weighted" in rows[0] else "S_weighted"
        lines.append(f"{label} & {stat(rows, 'S_full')} & {stat(rows, 'S_frozen')} & {stat(rows, c)} \\\\")
    return r"""\begin{table}[t]
\centering
\small
\begin{tabular}{lrrr}
\toprule
Arm & (a) by full damage & (b) by frozen damage & (c) all units, weighted \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{Sensitivity of the two-path coupling to the unit-selection rule (post hoc, not preregistered). Median per-seed $S$ over 10 deterministic retrainings of the original networks, with the number of negative seeds in parentheses. (a) is the rule used in the preregistered rounds: the four units with the largest damage after downstream recomputation. A unit whose downstream path opposes its ablation lowers its own damage under (a), so (a) favours relays. (b) selects the four units with the largest frozen damage $E[d^2]$; (c) averages all 16 units weighted by frozen damage.}
\label{tab:selection}
\end{table}
"""


ARMS = [("linear_N", "linear", "Clean"), ("linear_S", "linear", "Shared noise (S)"), ("linear_I", "linear", "Independent draws (I)"),
        ("linear_J", "linear", r"Independent, $\sigma\sqrt2$ (J)"), ("linear_E", "linear", "Shared, equal initial split (E)"),
        ("linear_G", "linear", r"Shared $+\,Q_-$ (G)"), ("linear_U", "linear", r"Shared $+\,Q_+$ (U)"),
        ("linear_P", "linear", r"Clean $+\,Q_+$ (P)"), ("linear_B", "linear", r"Clean $+\,Q_+ + Q_-$ (B)"),
        ("linear_W", "linear", "Shared, weight decay 1 (W)"),
        ("tanh_N", "tanh", "Clean"), ("tanh_S", "tanh", "Shared noise (S)"), ("tanh_I", "tanh", "Independent draws (I)"),
        ("tanh_G", "tanh", r"Shared $+\,Q_-$ (G)"), ("tanh_U", "tanh", r"Shared $+\,Q_+$ (U)"),
        ("tanh_W", "tanh", "Shared, weight decay 1 (W)")]
ROWS = [("H29_1", "Sharing is more oppositional than independent draws", r"$L(S,I)\wedge L(S,J)$"),
        ("H29_2a", "The expected linear penalty suffices", r"$L(P,B)\wedge D_B<D_P/2$"),
        ("H29_2b", "The initial split matters", r"$L(S,E)\wedge D_E<D_S\wedge|T_E/T_S-1|\le0.2$"),
        ("H29_2c", "Extra difference pressure acts selectively (linear)", r"$L(S,G)\wedge L(U,G)\wedge\dots$"),
        ("H29_2d", "Same in tanh", r"$L(S,G)\wedge L(U,G)\wedge\dots$"),
        ("H29_3", "Linear shared noise usually gives a counterweight", r"$C_S>0\wedge S_{\mathrm{w}}<0$"),
        ("H29_4", "Aggregate output protection", r"$K_S>0$")]


def r29_tables():
    o = load("round29v5.json")
    fin = {}
    for r in o["records"]:
        fin.setdefault(r["arm"], []).append(r["final"])
    lines = []
    for arm, act, label in ARMS:
        f = fin[arm]
        c = np.array([x["C"] for x in f])
        k = np.array([x["K"] for x in f])
        fit = np.array([x["fit"] for x in f])
        lines.append(f"{act} & {label} & {np.median(c):+.2f} & {int((c > 0).sum())}/10 & {np.median(k):+.2f} & "
                     f"{int((k > 0).sum())}/10 & {np.median(fit):.4f} \\\\")
    arms_tex = r"""\begin{table}[t]
\centering
\small
\begin{tabular}{llrrrrr}
\toprule
Branch & Arm & $C$ & $C>0$ & $K$ & $K>0$ & Fit \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\caption{Opposition $C$ and protection $K$ by training arm (R29, seeds 20--29, protocol frozen before the run; medians over seeds; all 16 units, no selection). $C>0$ is opposition, $K>0$ is less squared output displacement than with the downstream path frozen. Fit is held-out relative MSE. $Q_\pm=\sigma^2\,\mathbb{E}\sum_i h_i^2(a_i\pm g_i)^2$ are analytic penalties on the sum and the difference of the two paths' sensitivities.}
\label{tab:r29arms}
\end{table}
"""
    t = o["tests"]
    vl = []
    for key, q, cond in ROWS:
        x = t[key]
        lab = x.get("fit_label") or ""
        lab = {"FIT_COMPARABLE": "fit comparable", "FIT_UNRESOLVED": "fit unresolved"}.get(lab, "")
        verdict = x["verdict"].replace("_", " ").lower()
        status = "" if x["status"] == "CONFIRMATORY" else " (exploratory)"
        joint = f"; {x['joint_fit_count']} with fit" if "joint_fit_count" in x else ""
        vl.append(f"{key.replace('_', '.').replace('H29.', 'H29.')} & {q} & {cond} & {x['count']}/10{joint} & {verdict}{', ' + lab if lab else ''}{status} \\\\")
    rows_tex = r"""\begin{table}[t]
\centering
\small
\begin{tabular}{>{\raggedright\arraybackslash}p{1.1cm}>{\raggedright\arraybackslash}p{4.4cm}>{\raggedright\arraybackslash}p{4.3cm}>{\raggedright\arraybackslash}p{1.9cm}>{\raggedright\arraybackslash}p{2.4cm}}
\toprule
Row & Question & Per-seed condition & Seeds & Verdict \\
\midrule
""" + "\n".join(vl) + r"""
\bottomrule
\end{tabular}
\caption{R29 verdicts, tested in the fixed order shown; testing stops at the first row that is not supported, and later rows are exploratory. $L(X,Y)$ means $C_X-C_Y>0.10$ and $C_Y<-0.10$ in the same seed. 9--10 seeds: supported; 6--8: intermediate; 0--5: not supported. A supported row is fit-comparable only if at least 9 seeds also have held-out fits within 0.01 for every compared pair.}
\label{tab:r29rows}
\end{table}
"""
    return arms_tex, rows_tex


if __name__ == "__main__":
    open(f"{OUT}/tab_selection.tex", "w").write(selection_table())
    a, b = r29_tables()
    open(f"{OUT}/tab_r29_arms.tex", "w").write(a)
    open(f"{OUT}/tab_r29_rows.tex", "w").write(b)
