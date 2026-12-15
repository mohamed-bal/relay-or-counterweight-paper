import json
import re
from pathlib import Path

import numpy as np

from .paths import Layout

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8985", "#e4e3df", "#fcfcfb"
BLUE, RED, GREEN, AMBER = "#2a78d6", "#e34948", "#1baf7a", "#eda100"
SIZES = ("14m", "31m", "70m", "160m", "410m", "1b", "1.4b")
PARAMS = {"14m": 14e6, "31m": 31e6, "70m": 70e6, "160m": 160e6, "410m": 410e6, "1b": 1.0e9, "1.4b": 1.4e9}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "text.color": INK,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
        }
    )
    return plt


def _load(layout: Layout, name: str):
    path = layout.results / name
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return json.loads(path.read_text(encoding="utf-8"))


def _tex_rows(path: Path) -> list[list[str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.endswith(r"\\") and "&" in line and not line.startswith(("Size", "Branch", "Arm")):
            rows.append([c.strip() for c in line[:-2].split("&")])
    return rows


def _num(cell: str) -> float | None:
    return None if cell in ("--", "") else float(cell)


def _dots(ax, rows, xlabel, left="counterweight", right="relay", negative_is_counterweight=True, side_labels=True):
    rng = np.random.default_rng(0)
    for i, (_, values) in enumerate(rows):
        v = np.asarray(values, dtype=float)
        colors = [BLUE if (x < 0) == negative_is_counterweight else RED for x in v]
        ax.scatter(
            v, i + rng.uniform(-0.17, 0.17, len(v)), s=26, c=colors, edgecolors=SURFACE, linewidths=1.0, zorder=3
        )
        m = float(np.median(v))
        ax.plot([m, m], [i - 0.32, i + 0.32], color=INK, lw=2.2, zorder=4)
    ax.axvline(0, color=MUTED, lw=0.9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for label, _ in rows])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    if not side_labels:
        return
    lo, hi = ax.get_xlim()
    ax.text(lo, -0.9, left, color=BLUE if negative_is_counterweight else RED, ha="left", va="bottom")
    ax.text(hi, -0.9, right, color=RED if negative_is_counterweight else BLUE, ha="right", va="bottom")


def shared_vs_independent(layout: Layout, plt, out: Path) -> Path:
    d = _load(layout, "round23_shared.json")
    order = [
        ("NONE", "no noise"),
        ("DO_SHARED", "dropout, one mask for both paths"),
        ("DO_INDEP", "dropout, independent masks"),
        ("MULT_SHARED", "multiplicative, one draw for both paths"),
        ("MULT_INDEP", "multiplicative, independent draws"),
        ("DO_SKIP", "dropout on the direct path only"),
        ("DO_DEEP", "dropout on the downstream path only"),
    ]
    rows = [(label, [r["S"] for r in d["arms"][arm]]) for arm, label in order]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    _dots(ax, rows, "per-seed coupling S (mean ρ over selected units)")
    path = out / "r23_shared_vs_independent.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def opposition_by_arm(layout: Layout, plt, out: Path) -> Path:
    d = _load(layout, "round29v5.json")
    fin: dict[str, list[dict]] = {}
    for r in d["records"]:
        fin.setdefault(r["arm"], []).append(r["final"])
    arms = [
        ("linear_N", "clean"),
        ("linear_S", "shared noise (S)"),
        ("linear_I", "independent draws (I)"),
        ("linear_E", "shared, equal initial split (E)"),
        ("linear_G", "shared + difference penalty (G)"),
        ("linear_U", "shared + sum penalty (U)"),
        ("linear_P", "clean + sum penalty (P)"),
        ("linear_B", "clean + sum + difference (B)"),
        ("linear_W", "shared, weight decay (W)"),
    ]
    tanh = [
        ("tanh_N", "clean"),
        ("tanh_S", "shared noise (S)"),
        ("tanh_I", "independent draws (I)"),
        ("tanh_G", "shared + difference penalty (G)"),
        ("tanh_U", "shared + sum penalty (U)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), gridspec_kw={"width_ratios": [9, 5]})
    for ax, group, title in ((axes[0], arms, "linear branch"), (axes[1], tanh, "tanh branch")):
        rows = [(label, [f["C"] for f in fin[arm]]) for arm, label in group]
        _dots(ax, rows, "opposition C per seed", negative_is_counterweight=False, side_labels=False)
        ax.set_title(title, color=INK2, fontsize=9)
    fig.tight_layout()
    fig.text(0.5, 1.02, "blue: opposition (C > 0)     red: cooperation (C < 0)", ha="center", color=INK2)
    path = out / "r29_opposition_by_arm.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def pythia(layout: Layout, plt, out: Path) -> Path:
    size_rows = _tex_rows(layout.paper / "tables" / "tab_r17_size.tex")
    time_rows = _tex_rows(layout.paper / "tables" / "tab_r17_time.tex")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    ax = axes[0]
    for task, color, label in (("induction_w", BLUE, "induction"), ("ioi", AMBER, "IOI")):
        pts = [(PARAMS[r[0]], _num(r[5]), int(r[2])) for r in size_rows if r[1] == task and _num(r[5]) is not None]
        x = [p[0] for p in pts]
        y = [p[1] for p in pts]
        ax.plot(x, y, color=color, lw=1.6, zorder=2, label=label)
        for xi, yi, n in pts:
            ax.scatter([xi], [yi], s=34, color=color if n > 1 else SURFACE, edgecolors=color, linewidths=1.4, zorder=3)
    ax.set_xscale("log")
    ax.axhline(0, color=MUTED, lw=0.9)
    ax.set_xlabel("parameters (final checkpoint)")
    ax.set_ylabel(r"$\rho_{\mathrm{blocks}}$  (median over runs)")
    ax.set_title("block coupling by model size", color=INK2, fontsize=9)
    ax.legend(frameon=False, loc="lower left")
    ax.text(0.99, 0.97, "hollow: one run", transform=ax.transAxes, ha="right", va="top", color=MUTED, fontsize=8)
    ax = axes[1]
    styles = {"160m": "--", "410m": "-"}
    for (size, task), color in {
        ("160m", "induction_w"): BLUE,
        ("410m", "induction_w"): BLUE,
        ("160m", "ioi"): AMBER,
        ("410m", "ioi"): AMBER,
    }.items():
        pts = [(int(r[2]), _num(r[4])) for r in time_rows if r[0] == size and r[1] == task and _num(r[4]) is not None]
        name = "induction" if task == "induction_w" else "IOI"
        ax.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            styles[size],
            color=color,
            marker="o",
            ms=4,
            lw=1.5,
            label=f"{size} {name}",
        )
    ax.set_xscale("log")
    ax.axhline(0, color=MUTED, lw=0.9)
    ax.set_xlabel("training step")
    ax.set_ylabel(r"$\rho_{\mathrm{blocks}}$")
    ax.set_title("during training (160M dashed, 410M solid)", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    for a in axes:
        a.grid(color=GRID, lw=0.6)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    path = out / "r17_pythia_size_and_training.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def selection_rule(layout: Layout, plt, out: Path) -> Path:
    spec = [
        ("selection_reanalysis_r13.json", "NONE", "no noise (R13)"),
        ("selection_reanalysis_r13.json", "DO", "dropout on h1 (R13)"),
        ("selection_reanalysis_r13.json", "MULT", "multiplicative on h1 (R13)"),
        ("selection_reanalysis_r13.json", "INPUT", "input noise (R13)"),
        ("selection_reanalysis_r13.json", "H2DO", "dropout on h2 (R13)"),
        ("selection_reanalysis_r23.json", "DO_SHARED", "dropout, one draw (R23)"),
        ("selection_reanalysis_r23.json", "DO_INDEP", "dropout, one draw per path (R23)"),
        ("selection_reanalysis_r23.json", "MULT_SHARED", "multiplicative, one draw (R23)"),
        ("selection_reanalysis_r23.json", "MULT_INDEP", "multiplicative, per path (R23)"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for i, (f, arm, _label) in enumerate(spec):
        rows = _load(layout, f)[arm]
        key = "S_all_weighted" if "S_all_weighted" in rows[0] else "S_weighted"
        a = float(np.median([r["S_full"] for r in rows]))
        c = float(np.median([r[key] for r in rows]))
        ax.plot([a, c], [i, i], color=GRID, lw=3, zorder=1)
        ax.scatter([a], [i], s=40, color=MUTED, zorder=3, label="registered rule (a)" if i == 0 else None)
        ax.scatter(
            [c],
            [i],
            s=40,
            color=BLUE if c < 0 else RED,
            zorder=4,
            label="neutral rule (c), all units weighted" if i == 0 else None,
        )
    ax.axvline(0, color=MUTED, lw=0.9)
    ax.set_yticks(range(len(spec)))
    ax.set_yticklabels([s[2] for s in spec])
    ax.invert_yaxis()
    ax.set_xlabel("median per-seed coupling S")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
    path = out / "selection_rule_sensitivity.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def drophead_mask(layout: Layout, plt, out: Path) -> Path:
    runs = [r for r in _load(layout, "round24_shared_tfm.jsonl") if r.get("record") == "run"]
    order = [
        ("NONE", "no dropout"),
        ("DH_SHARED", "DropHead, one mask for every reader"),
        ("DH_SPLIT", "DropHead, direct readout split from later sublayers"),
        ("DH_INDEP", "DropHead, one mask per reader"),
    ]
    rows = [(label, [r["final"]["c_dr_blocks"] for r in runs if r["arm"] == arm]) for arm, label in order]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    _dots(ax, rows, r"block term $c^{\mathrm{blocks}}_{dr}$ per seed")
    path = out / "r24_drophead_mask.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


FIGURES = (shared_vs_independent, opposition_by_arm, pythia, selection_rule, drophead_mask)


LEDGER_ROW = re.compile(r"^(\S+) & (.+) & (.+) \\\\$")


def _md(cell: str) -> str:
    cell = cell.replace(r"\%", "%").replace(r"\,", " ").replace("$\\le", "$\\le ")
    return cell.replace("|", r"\|")


def _mark(outcome: str) -> str:
    low = outcome.lower()
    if low.startswith("failed"):
        return "❌"
    if low.startswith("supported") and "not robust" not in low:
        return "✅"
    return "◐"


def ledger(layout: Layout, out: Path) -> Path:
    rows = []
    for line in (layout.paper / "tables" / "tab_ledger.tex").read_text(encoding="utf-8").splitlines():
        m = LEDGER_ROW.match(line.strip())
        if m and m.group(1) != "ID":
            rows.append(m.groups())
    counts = {k: sum(_mark(r[2]) == k for r in rows) for k in ("✅", "❌", "◐")}
    lines = [
        "# Ledger of preregistered predictions",
        "",
        "Every prediction tested for the paper, in the order it was tested, as in the paper's ledger table "
        "(`paper/tables/tab_ledger.tex`). Generated by `rcpaper readme`.",
        "",
        f"{len(rows)} predictions: ✅ {counts['✅']} supported, ❌ {counts['❌']} failed, "
        f"◐ {counts['◐']} partial, held as expected, or not robust to the neutral selection rule.",
        "",
        "| | ID | Preregistered prediction | Outcome |",
        "|---|---|---|---|",
    ]
    lines += [f"| {_mark(o)} | {i} | {_md(p)} | {_md(o)} |" for i, p, o in rows]
    path = out / "LEDGER.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def build(layout: Layout, out: Path | None = None) -> list[Path]:
    plt = _plt()
    figures = out or layout.root / "docs" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    made = [f(layout, plt, figures) for f in FIGURES]
    return [*made, ledger(layout, figures.parent)]
