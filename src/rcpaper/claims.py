import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .paths import Layout


@dataclass(frozen=True)
class Claim:
    name: str
    tex: str
    snippet: str
    expected: str
    compute: Callable[[Layout], str]


def _json(layout: Layout, name: str):
    return json.loads((layout.results / name).read_text(encoding="utf-8"))


def _jsonl(layout: Layout, name: str) -> list[dict]:
    text = (layout.results / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _source(layout: Layout, name: str) -> str:
    return layout.frozen_file(name).read_text(encoding="utf-8")


def _r12(layout: Layout) -> str:
    t = _json(layout, "round12_confirm_results.json")["tests"]
    p = t["p_DO_lt_NONE"]
    return f"{t['medians']['DO']:+.2f} {t['medians']['NONE']:+.2f} {p:.0e}"


def _r18_slopes(layout: Layout) -> str:
    runs = [r for r in _jsonl(layout, "round18_dose.jsonl") if r.get("record") == "run"]
    out = []
    for task in ("induction_w", "ioi"):
        rs = [
            r
            for r in runs
            if r["repo"].startswith("EleutherAI/pythia-410m") and r["step"] == 143000 and r["task"] == task
        ]
        doses = ("0.03", "0.1", "0.3", "1.0" if "1.0" in rs[0]["summary"] else "1")
        out.append(" ".join(f"{np.median([r['summary'][d]['b_blocks'] for r in rs]):+.2f}" for d in doses))
    return " | ".join(out)


def _r18c_ratio(layout: Layout) -> str:
    s = _json(layout, "round18c_summary_rerun.json")
    return f"{s['primary']['410m/induction_w']['median_damage_ratio']:.2f}"


def _r30_step(layout: Layout) -> dict:
    steps = [r for r in _jsonl(layout, "round30_screen_pilot.jsonl") if r.get("record") == "step"]
    return [r for r in steps if r["step"] == 10000][-1]


def _abx(step: dict, head: str, family: str) -> np.ndarray:
    return np.asarray(step["sums"][f"{head}|{family}"], dtype=float).sum(0)


def _k(s: np.ndarray) -> float:
    a, b, x = s
    return float((-2 * x - b) / a)


def _r30_energy(layout: Layout) -> str:
    step = _r30_step(layout)
    heads = [f"{a},{b}" for a, b in step["heads"]]
    energy = {h: _abx(step, h, "mean")[0] for h in heads}
    top = max(energy, key=energy.get)
    rest = sum(_abx(step, h, "mean") for h in heads if h != top)
    return f"L{top.replace(',', 'H')} {100 * energy[top] / sum(energy.values()):.0f}% {_k(rest):+.2f}"


def _r30_all_heads(layout: Layout) -> str:
    step = _r30_step(layout)
    null = f"{step['null_head'][0]},{step['null_head'][1]}"
    heads = sorted({k.split("|")[0] for k in step["sums"] if k.endswith("|mean")} - {null})
    ks = [_k(_abx(step, h, "mean")) for h in heads]
    pooled = _k(sum(_abx(step, h, "mean") for h in heads))
    return f"{pooled:+.2f} {sum(k > 0 for k in ks)}/{len(heads)}"


def _r30_advantage(layout: Layout) -> str:
    s = _json(layout, "round30_screen_pilot_analysis.json")["steps"]["10000"]
    a, f = s["advantage"], s["families"]
    return (
        f"{a['C_grad']:.2f} {a['C_rot']:.2f} {a['value']:+.2f} [{a['lo']:+.2f},{a['hi']:+.2f}] "
        f"{a['heads_positive']}/5 {f['grad_pm1']['K']:+.2f} {f['mean']['K']:+.2f}"
    )


def _r10(layout: Layout) -> str:
    d = _json(layout, "round10_derivation_results.json")
    rows = [r for r in d["P1"]["rows"] if r["p"] in (0.3, 0.4)]
    kappa = [r["kappa"] for r in rows]
    damage = [r["damage_frozen"] for r in rows]
    return (
        f"{100 * d['P0']['rel_err']:.0f}% kappa {min(kappa):.0f}..{max(kappa):.1f} "
        f"damage {min(damage):.0e}..{max(damage):.0e}"
    )


def _design(layout: Layout) -> str:
    r17 = _source(layout, "round17_pythia.py")
    r18 = _source(layout, "round18_dose.py")
    r12 = _source(layout, "round12_confirm.py")
    gate = re.search(r"ACC_GATE = dict\(induction_w=([\d.]+), ioi=([\d.]+)\)", r17).groups()
    tail = re.search(r"TAIL_MAX = ([\d.]+)", r17).group(1)
    doses = re.search(r"DOSES = \(([^)]*)\)", r18).group(1)
    lr = re.search(r"torch\.optim\.Adam\(params, ([\de.-]+)\)", r12).group(1)
    return f"acc {gate[0]} ioi {gate[1]} tail {tail} doses {doses} lr {lr}"


CLAIMS = (
    Claim("r12_confirmatory", "main.tex", "median $S=-0.52$ against $+0.69$", "-0.52 +0.69 9e-05", _r12),
    Claim(
        "r18_intermediate_doses",
        "sections/pythia.tex",
        "$-0.46$, $-0.46$, $-0.43$ and $-0.32$",
        "-0.46 -0.46 -0.43 -0.32 | -0.12 -0.12 -0.12 -0.11",
        _r18_slopes,
    ),
    Claim("r18c_control_damage", "sections/pythia.tex", "(median ratio $0.04$)", "0.04", _r18c_ratio),
    Claim(
        "r30_one_head",
        "sections/pythia.tex",
        "77\\% of its direct energy came from one head",
        "L4H6 77% -0.05",
        _r30_energy,
    ),
    Claim("r30_all_heads", "sections/pythia.tex", "with 13 of 40 heads positive", "+0.05 13/40", _r30_all_heads),
    Claim(
        "r30_advantage",
        "sections/pythia.tex",
        "pooled $C$ $0.38$ against $0.46$",
        "0.38 0.46 -0.08 [-0.12,-0.04] 0/5 -0.93 +0.43",
        _r30_advantage,
    ),
    Claim(
        "r10_second_order_and_kappa",
        "main.tex",
        "underestimates the excess loss by 44\\%",
        "44% kappa -18..-0.6 damage 2e-04..4e-03",
        _r10,
    ),
    Claim(
        "design_constants",
        "sections/pythia.tex",
        "at least 75\\% of IOI prompts",
        "acc 0.5 ioi 0.75 tail 0.5 doses 0.0, 0.03, 0.1, 0.3, 1.0 lr 3e-3",
        _design,
    ),
)


@dataclass
class Result:
    claim: Claim
    found: bool
    value: str
    ok: bool


def check(layout: Layout) -> list[Result]:
    out = []
    for c in CLAIMS:
        text = (layout.paper / Path(c.tex)).read_text(encoding="utf-8")
        found = c.snippet in text
        try:
            value = c.compute(layout)
        except (KeyError, IndexError, FileNotFoundError, AttributeError) as e:
            value = f"error: {e!r}"
        out.append(Result(c, found, value, found and value == c.expected))
    return out
