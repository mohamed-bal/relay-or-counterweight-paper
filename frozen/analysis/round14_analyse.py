import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu

RUNS = "/home/user/genesis/round14_tfm_runs.jsonl"
OUT = "/home/user/genesis/round14_tfm_results.json"
FIG = "/home/user/genesis/paper/figures"

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8985", "#e4e3df", "#fcfcfb"
BLUE, RED = "#2a78d6", "#e34948"
CAT = {"NONE": "#2a78d6", "DROPHEAD": "#eb6834", "RESDO": "#1baf7a", "NOLN": "#eda100"}
LABEL = {"NONE": "no dropout", "DROPHEAD": "DropHead 0.2", "RESDO": "residual dropout 0.1", "NOLN": "no LayerNorm"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "pdf.fonttype": 42,
})

rows = [json.loads(l) for l in open(RUNS)]
arms = ("NONE", "DROPHEAD", "RESDO", "NOLN")
by = {a: sorted([r for r in rows if r["arm"] == a], key=lambda r: r["seed"]) for a in arms}


def col(a, k):
    return [r["final"][k] for r in by[a]]


gate = max(r["final"]["bookkeeping_max"] for r in rows)
res = dict(n={a: len(by[a]) for a in arms}, gate_T0_max_err=gate, gate_T0_pass=bool(gate < 1e-3),
           acc={a: [r["acc"] for r in by[a]] for a in arms})
for k in ("rho", "rho_blocks", "c_dr", "c_dr_ln", "c_dr_blocks"):
    res[k] = {a: col(a, k) for a in arms}
    res[k + "_median"] = {a: float(np.median(col(a, k))) for a in arms}

res["T1"] = dict(ln_neg=sum(v < 0 for v in col("NONE", "c_dr_ln")),
                 blocks_pos=sum(v > 0 for v in col("NONE", "c_dr_blocks")))
res["T1"]["pass"] = bool(res["T1"]["ln_neg"] >= 7 and res["T1"]["blocks_pos"] >= 7)
p_dh = float(mannwhitneyu(col("DROPHEAD", "c_dr_blocks"), col("NONE", "c_dr_blocks"), alternative="less").pvalue)
p_rd = float(mannwhitneyu(col("RESDO", "c_dr_blocks"), col("NONE", "c_dr_blocks"), alternative="less").pvalue)
res["T2"] = dict(p_DROPHEAD_lt_NONE=p_dh, p_RESDO_lt_NONE=p_rd,
                 drophead_blocks_neg=sum(v < 0 for v in col("DROPHEAD", "c_dr_blocks")))
res["T2"]["pass"] = bool(p_dh < 0.05 and p_rd < 0.05)
res["T2"]["strong_pass"] = bool(res["T2"]["drophead_blocks_neg"] >= 6)
ok = [r for r in by["NOLN"] if r["acc"] >= 0.9]
res["T3"] = dict(n_ok=len(ok), rho_pos=sum(r["final"]["rho"] > 0 for r in ok))
res["T3"]["pass"] = bool(res["T3"]["rho_pos"] >= 7)
p_rho_dh = float(mannwhitneyu(col("DROPHEAD", "rho"), col("NONE", "rho"), alternative="less").pvalue)
res["exploratory"] = dict(p_rho_DROPHEAD_lt_NONE=p_rho_dh,
                          p_ln_DROPHEAD_lt_NONE=float(mannwhitneyu(col("DROPHEAD", "c_dr_ln"), col("NONE", "c_dr_ln"),
                                                                   alternative="less").pvalue))
json.dump(res, open(OUT, "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if k in ("n", "gate_T0_pass", "rho_median", "c_dr_ln_median",
                                                          "c_dr_blocks_median", "T1", "T2", "T3", "exploratory")},
                 indent=1))

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=False)
rng = np.random.default_rng(0)
for ax, key, title in ((axes[0], "c_dr_ln", "LayerNorm term  $c_{dr}^{\\mathrm{LN}}$"),
                       (axes[1], "c_dr_blocks", "block term  $c_{dr}^{\\mathrm{blocks}}$")):
    for i, a in enumerate(arms):
        v = np.array(col(a, key))
        ax.scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=26, c=[BLUE if x < 0 else RED for x in v],
                   edgecolors=SURFACE, linewidths=1.1, zorder=3)
        m = float(np.median(v))
        ax.plot([m, m], [i - 0.3, i + 0.3], color=INK, lw=2, zorder=4)
    ax.axvline(0, color=MUTED, lw=0.9)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([LABEL[a] for a in arms] if ax is axes[0] else [])
    ax.invert_yaxis()
    ax.set_title(title, fontsize=9, color=INK2)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
axes[1].set_xlabel("per-seed median over top-4 heads")
axes[0].set_xlabel("per-seed median over top-4 heads")
fig.tight_layout()
fig.savefig(f"{FIG}/fig4_transformer_decomposition.pdf", bbox_inches="tight")
fig.savefig(f"{FIG}/fig4_transformer_decomposition.png", dpi=220, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(5.6, 3.2))
for a in arms:
    steps = sorted(int(s) for s in by[a][0]["traj"].keys())
    mat = np.array([[r["traj"][str(s)]["c_dr_blocks"] for s in steps] for r in by[a]])
    med = np.median(mat, 0)
    ax.fill_between(steps, np.percentile(mat, 25, 0), np.percentile(mat, 75, 0), color=CAT[a], alpha=0.14, lw=0)
    ax.plot(steps, med, color=CAT[a], lw=2, marker="o", ms=5, markeredgecolor=SURFACE, markeredgewidth=1.2)
    ax.text(steps[-1] * 1.08, med[-1], LABEL[a], color=INK2, fontsize=7.5, va="center")
ax.set_xscale("log")
ax.axhline(0, color=MUTED, lw=0.9)
ax.set_xlabel("training step")
ax.set_ylabel("block term $c_{dr}^{\\mathrm{blocks}}$ (median, IQR)")
ax.grid(axis="y", color=GRID, lw=0.6)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.savefig(f"{FIG}/fig5_transformer_trajectories.pdf", bbox_inches="tight")
fig.savefig(f"{FIG}/fig5_transformer_trajectories.png", dpi=220, bbox_inches="tight")
print("figures ok")
