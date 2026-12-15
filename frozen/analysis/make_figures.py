import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = "/home/user/genesis/paper/figures"
os.makedirs(OUT, exist_ok=True)

INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8985"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
BLUE = "#2a78d6"
RED = "#e34948"
NEUTRAL = "#a3a29e"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2,
    "axes.linewidth": 0.8,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "pdf.fonttype": 42,
})

r12 = json.load(open("/home/user/genesis/round12_confirm_results.json"))
r13 = json.load(open("/home/user/genesis/round13_mechanism_results.json"))


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def node(ax, xy, label, color=INK2, fill=SURFACE, r=0.32, lw=1.2):
    ax.add_patch(Circle(xy, r, facecolor=fill, edgecolor=color, lw=lw, zorder=3))
    ax.text(*xy, label, ha="center", va="center", fontsize=10, color=INK, zorder=4)


def arrow(ax, a, b, color=MUTED, lw=1.2, rad=0.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=10, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=11, shrinkB=11, zorder=2))


def figure1():
    fig = plt.figure(figsize=(7.2, 2.7))
    ax = fig.add_axes([0.0, 0.0, 0.56, 1.0])
    ax.set_xlim(0, 7.2)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    node(ax, (0.6, 1.6), "$x$")
    node(ax, (2.3, 1.6), "$h_1^{(i)}$", color=INK, fill="#f0efec", lw=1.6)
    node(ax, (4.2, 0.75), "$h_2$")
    node(ax, (6.3, 1.6), "$y$")
    arrow(ax, (0.6, 1.6), (2.3, 1.6))
    arrow(ax, (2.3, 1.6), (6.3, 1.6), color=INK2, lw=1.4)
    arrow(ax, (2.3, 1.6), (4.2, 0.75), color=INK2, lw=1.4)
    arrow(ax, (4.2, 0.75), (6.3, 1.6), color=INK2, lw=1.4)
    ax.text(4.25, 1.83, "direct path $a_i$", ha="center", fontsize=8.5, color=INK2)
    ax.text(5.55, 0.82, "downstream", ha="center", fontsize=8.5, color=INK2)
    ax.add_patch(FancyBboxPatch((1.62, 2.35), 1.36, 0.5, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=SURFACE, edgecolor=INK2, lw=0.9))
    ax.text(2.3, 2.6, "ablate unit $i$", ha="center", va="center", fontsize=8.5, color=INK)
    ax.text(0.15, 3.15, "a", fontsize=11, fontweight="bold", color=INK)
    ax.text(3.6, 2.95, r"$d = y_{\mathrm{frozen}} - y_{\mathrm{clean}}$", fontsize=9, color=INK)
    ax.text(3.6, 2.55, r"$r = y_{\mathrm{full}} - y_{\mathrm{frozen}}$", fontsize=9, color=INK)
    ax.text(3.6, 0.18, r"$\rho = \mathrm{corr}(d, r)$:  $\rho<0$ counterweight,  $\rho>0$ relay",
            fontsize=8.5, color=INK2)

    bx = fig.add_axes([0.66, 0.2, 0.32, 0.68])
    doses = sorted(r12["gate0"]["values"].keys(), key=float)
    xs = [float(d) for d in doses]
    series = (("AMP", RED, "relay (built)"), ("NULL", NEUTRAL, "no pathway (built)"),
              ("COMP", BLUE, "counterweight (built)"))
    for key, col, lab in series:
        ys = [r12["gate0"]["values"][d][key] for d in doses]
        bx.plot(xs, ys, color=col, lw=2, marker="o", ms=5, zorder=3)
        bx.text(xs[-1] + 0.05, ys[-1], lab, color=INK2, fontsize=7.5, va="center", clip_on=False)
    bx.set_xlim(0.2, 1.05)
    bx.set_ylim(-1.15, 1.15)
    bx.set_xticks(xs)
    bx.set_yticks([-1, 0, 1])
    bx.set_xlabel("ablation dose $\\alpha$")
    bx.set_ylabel("measured $\\rho$")
    bx.grid(axis="y", color=GRID, lw=0.6)
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    fig.text(0.6, 0.93, "b", fontsize=11, fontweight="bold", color=INK)
    save(fig, "fig1_instrument")


def figure2():
    rows = [
        ("noise on $h_1$", "dropout 0.2", r13["arms"]["DO"]),
        ("noise on $h_1$", "multiplicative", r13["arms"]["MULT"]),
        ("noise on $h_1$", "additive", r13["arms"]["ADD"]),
        ("no internal noise", "none", r13["arms"]["NONE"]),
        ("no internal noise", "ReLU (sparse)", r13["arms"]["RELU"]),
        ("no internal noise", "ReLU + L1", r13["arms"]["RELU-L1"]),
        ("no internal noise", "label noise 0.25*", r12["arms"]["LN-low"]),
        ("no internal noise", "label noise 0.5*", r12["arms"]["LN-high"]),
        ("noise elsewhere", "input noise", r13["arms"]["INPUT"]),
        ("noise elsewhere", "dropout on $h_2$", r13["arms"]["H2DO"]),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    rng = np.random.default_rng(0)
    ypos = []
    y = 0.0
    last_group = None
    group_spans = {}
    for grp, lab, data in rows:
        if last_group is not None and grp != last_group:
            y += 0.6
        ypos.append(y)
        group_spans.setdefault(grp, []).append(y)
        last_group = grp
        y += 1.0
    ax.axvline(0, color=MUTED, lw=0.9, zorder=1)
    for (grp, lab, data), yy in zip(rows, ypos):
        s = np.array([d["S"] for d in data])
        cols = [BLUE if v < 0 else RED for v in s]
        jitter = rng.uniform(-0.18, 0.18, len(s))
        ax.scatter(s, yy + jitter, s=30, c=cols, edgecolors=SURFACE, linewidths=1.2, zorder=3)
        med = float(np.median(s))
        ax.plot([med, med], [yy - 0.32, yy + 0.32], color=INK, lw=2, solid_capstyle="round", zorder=4)
    ax.set_yticks(ypos)
    ax.set_yticklabels([lab for _, lab, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(-1.05, 1.05)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel(r"per-seed coupling $S$ (mean $\rho$ over top-4 units)")
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for grp, ys in group_spans.items():
        ax.text(1.08, np.mean(ys), grp, transform=ax.get_yaxis_transform(), fontsize=8, color=INK2,
                va="center", ha="left")
    ax.text(-1.0, -1.0, "counterweight", color=BLUE, fontsize=8.5, ha="left")
    ax.text(1.0, -1.0, "relay", color=RED, fontsize=8.5, ha="right")
    save(fig, "fig2_noise_locus")


def figure3():
    arms = (("NONE", "none"), ("DO", "dropout on $h_1$"), ("MULT", "multiplicative on $h_1$"),
            ("H2DO", "dropout on $h_2$"), ("INPUT", "input noise"))
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for (key, lab), col in zip(arms, CAT):
        rows = r13["arms"][key]
        steps = sorted(int(k) for k in rows[0]["traj"].keys())
        mat = np.array([[r["traj"][str(s)] for s in steps] for r in rows])
        med = np.median(mat, 0)
        lo, hi = np.percentile(mat, 25, 0), np.percentile(mat, 75, 0)
        ax.fill_between(steps, lo, hi, color=col, alpha=0.14, lw=0)
        ax.plot(steps, med, color=col, lw=2, marker="o", ms=5, markeredgecolor=SURFACE, markeredgewidth=1.2)
        ax.text(steps[-1] + 80, med[-1], lab, color=INK2, fontsize=7.5, va="center")
    ax.axhline(0, color=MUTED, lw=0.9)
    ax.set_xlim(-100, 3200)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("training step")
    ax.set_ylabel("coupling $S$ (median, IQR band)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "fig3_trajectories")


figure1()
figure2()
figure3()
print("ok", sorted(os.listdir(OUT)))
