# Relay or Counterweight?

**Downstream responses to hidden-unit and attention-head ablation: code, frozen protocols, results and verification for the paper.**

[![ci](https://github.com/mohamed-bal/relay-or-counterweight-paper/actions/workflows/ci.yml/badge.svg)](https://github.com/mohamed-bal/relay-or-counterweight-paper/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![predictions](https://img.shields.io/badge/preregistered%20predictions-42-informational)
![failed](https://img.shields.io/badge/failed%20and%20reported-16-lightgrey)
![rerun](https://img.shields.io/badge/CPU%20experiments%20re--run-16%20of%2016%20match-brightgreen)

When one component of a trained network is removed, the components downstream of it either pass the damage on (a **relay**) or push back against it (a **counterweight**). Recent work showed that large language models carry counterweights before any ablation happens, and left open how training produces them. This repository holds everything behind the paper that studies that question one training factor at a time: the experiment code exactly as it was run, the protocols frozen before each confirmatory run, every result file the paper is built from, and the tools that check the three against each other.

<p align="center">
  <img src="docs/figures/fig1_instrument.png" width="880" alt="The readout: direct effect d and downstream response r of an ablated unit, and its calibration on constructed networks">
</p>
<p align="center"><sub><b>The readout.</b> (a) Ablating unit <i>i</i> has a direct effect <i>d</i> (downstream writes frozen) and a downstream response <i>r</i> (downstream recomputed). (b) ρ = corr(<i>d</i>, <i>r</i>) on networks built to be a relay, a counterweight or to have no pathway, at four ablation doses: +1, −1 and 0 every time.</sub></p>

## Contents

- [In one paragraph](#in-one-paragraph)
- [The readout](#the-readout)
- [Findings](#findings)
  - [1. Shared noise on a layer reverses the sign](#1-shared-noise-on-a-layer-reverses-the-sign)
  - [2. The sum penalty creates opposition; the initial split selects it](#2-the-sum-penalty-creates-opposition-the-initial-split-selects-it)
  - [3. Opposition is not protection](#3-opposition-is-not-protection)
  - [4. In small transformers the counterweight is the normalization](#4-in-small-transformers-the-counterweight-is-the-normalization)
  - [5. In Pythia, block counterweights appear with size](#5-in-pythia-block-counterweights-appear-with-size)
  - [6. What failed](#6-what-failed)
- [A correction we made to our own method](#a-correction-we-made-to-our-own-method)
- [The experiments](#the-experiments)
- [Why the results can be checked](#why-the-results-can-be-checked)
- [Quick start](#quick-start)
- [Commands](#commands)
- [Repository layout](#repository-layout)
- [Citation](#citation)

## In one paragraph

In two-path networks, noise on a layer makes the downstream path a counterweight only when the **same** noise reaches both paths that read the layer; the same noise drawn independently for each path leaves a relay in every seed. A second preregistered study traces this to the training loss: shared noise prices only the **sum** of the two paths' sensitivities, an analytic penalty on that sum creates opposition with no noise at all, and the initial split between the paths decides which way training goes. Opposition, however, rarely protects the output. In small transformers trained without dropout the per-example counterweight is the final LayerNorm, and in Pythia the downstream blocks become counterweights from 410M parameters on. Every hypothesis was frozen in a dated protocol before its run; 16 of the 42 predictions failed, and all are reported.

## The readout

Three forward passes per ablated component: clean, **frozen** (component replaced by its mean, every downstream write clamped to its clean value) and **full** (everything downstream recomputed).

$$d = y_{\text{frozen}} - y_{\text{clean}}, \qquad r = y_{\text{full}} - y_{\text{frozen}}, \qquad \rho = \mathrm{corr}(d, r) \in [-1, 1].$$

$\rho < 0$ is a counterweight, $\rho > 0$ a relay. With a final LayerNorm, a fourth pass recomputes only its statistics and splits the response exactly, $r = r_{\text{LN}} + r_{\text{blocks}}$.

The usual compensation ratio is an algebraic function of the covariance, which is why the paper does not rely on it:

$$\kappa = 1 - \frac{E[(d+r)^2]}{E[d^2]} = -\frac{2E[dr] + E[r^2]}{E[d^2]},$$

so a plain relay ($r = d$) sits at exactly $\kappa = -3$, and a small direct effect $E[d^2]$, which dropout produces, makes $\kappa$ unstable.

Pooled over many ablated units, with $A = \sum_i E[d_i^2]$, $B = \sum_i E[r_i^2]$, $X = \sum_i E[d_i r_i]$:

$$C = \frac{-2X}{A + B} \quad \text{(opposition)}, \qquad K = \frac{-2X - B}{A} \quad \text{(protection)}.$$

A response can oppose the damage ($C > 0$) and still enlarge the output change ($K < 0$): $r = -3d$ gives $C = 0.6$ and $K = -3$.

## Findings

### 1. Shared noise on a layer reverses the sign

<p align="center">
  <img src="docs/figures/fig2_noise_locus.png" width="760" alt="Per-seed coupling S for each noise condition in two-path networks">
</p>
<p align="center"><sub><b>Where the noise sits decides the sign</b> (rounds R12 and R13, original unit-selection rule). Each dot is one seed; bars are medians. Noise on the layer read by two paths gives mostly counterweights (blue); no internal noise, label noise, input noise or noise on the downstream layer gives mostly relays (red).</sub></p>

<p align="center">
  <img src="docs/figures/r23_shared_vs_independent.png" width="760" alt="Shared versus independent noise draws, per-seed coupling">
</p>
<p align="center"><sub><b>The draw has to be shared</b> (round R23, protocol frozen before the run, 10 fresh seeds per arm). One mask or draw for both paths: counterweight in 9/10 seeds, for dropout and for multiplicative noise. The same noise drawn independently per path: 0/10. One-sided Mann–Whitney, shared against independent: p = 9.1·10⁻⁵ for both.</sub></p>

Deleting units is not needed: Gaussian noise with dropout's mean and variance, which never deletes anything, has the same effect (H3, 10/10). Label noise, input noise and noise on the downstream layer do not produce counterweights.

<details>
<summary><b>Training dynamics: an early relay phase</b></summary>
<p align="center">
  <img src="docs/figures/fig3_trajectories.png" width="720" alt="Coupling S during training in two-path networks">
</p>
<p align="center"><sub>Coupling during training (round R13; median and interquartile band over 10 seeds). Every condition passes through a relay phase early in training (step 200); noise on the layer read by both paths turns it into a counterweight by step 800.</sub></p>
</details>

### 2. The sum penalty creates opposition; the initial split selects it

<p align="center">
  <img src="docs/figures/r29_opposition_by_arm.png" width="900" alt="Opposition C per seed for each training arm, linear and tanh branches">
</p>
<p align="center"><sub><b>Isolating the mechanism</b> (round R29, protocol frozen before the run, seeds 20–29, all 16 units, no selection). An analytic penalty on the summed sensitivity of the two paths (P, U) gives opposition in 10/10 seeds without any noise; adding a penalty on their difference (B, G) removes it at comparable fit; equalizing the initial split at a fixed initial function (E) turns shared-noise training from opposition to cooperation. The difference penalty acts selectively with a nonlinear (tanh) branch too.</sub></p>

To first order, a perturbation $u$ of unit $i$ shared by both paths changes the output by $(a_i + g_i)\,u$, where $a_i$ is the direct weight and $g_i$ the downstream sensitivity. The penalty $(a_i + g_i)^2$ contains a cross term $2a_i g_i$ that rewards opposite signs; independent draws remove it. The argument leaves the split between the paths free, and R29 shows that the initial split decides it.

### 3. Opposition is not protection

| arm (linear branch, R29) | opposition $C$ (median) | $C>0$ | protection $K$ (median) | $K>0$ |
|---|---|---|---|---|
| clean | −0.63 | 0/10 | −3.98 | 0/10 |
| shared noise | +0.11 | 7/10 | −0.09 | 3/10 |
| independent draws | −0.98 | 0/10 | −2.68 | 0/10 |
| shared + sum penalty | +0.26 | 10/10 | −0.01 | 4/10 |
| clean + sum penalty | +0.28 | 10/10 | −0.03 | 4/10 |

Under shared noise the downstream path opposes the ablation in most seeds but reduces the squared output change in few. Opposition under shared noise alone is weak and unreliable (7/10), so the preregistered sequence stopped there (H29.3).

### 4. In small transformers the counterweight is the normalization

<p align="center">
  <img src="docs/figures/fig4_transformer_decomposition.png" width="760" alt="LayerNorm term and block term of the coupling in 3-layer transformers">
</p>
<p align="center"><sub><b>Exact split of the response</b> (round R14; 3-layer pre-LN transformers trained from scratch on induction, 8 seeds per arm). The final-LayerNorm term is negative in every seed with LayerNorm; the block term is mostly positive.</sub></p>

<p align="center">
  <img src="docs/figures/r24_drophead_mask.png" width="760" alt="Block term per seed for shared and split DropHead masks">
</p>
<p align="center"><sub><b>The same rule holds in transformers</b> (round R24, protocol frozen before the run, 10 fresh seeds per arm). Whole-head dropout lowers the block term only when one mask reaches every reader of the head (p = 0.003 against no dropout). Splitting the direct readout from later sublayers (p = 0.007) or drawing one mask per reader (p = 1.2·10⁻⁴) removes the effect.</sub></p>

<details>
<summary><b>Block term during training</b></summary>
<p align="center">
  <img src="docs/figures/fig5_transformer_trajectories.png" width="680" alt="Block term during training in transformers">
</p>
<p align="center"><sub>Round R14; median and interquartile band over eight seeds.</sub></p>
</details>

Doubling depth and mixing three tasks moves these models the wrong way (round R16): deeper blocks become per-example relays.

### 5. In Pythia, block counterweights appear with size

<p align="center">
  <img src="docs/figures/r17_pythia_size_and_training.png" width="900" alt="Block coupling by Pythia model size and over training">
</p>
<p align="center"><sub><b>Public Pythia checkpoints, trained without dropout</b> (round R17). Left: block coupling at the final checkpoint by size, 10 seeds where available (hollow points: one run). Right: over training for the original run and seeds 1 and 2; at 410M both tasks start as relays and end as counterweights. Data from the tables that <code>rcpaper post</code> regenerates from <code>results/</code>.</sub></p>

| test at Pythia-410M | induction | IOI |
|---|---|---|
| block coupling at 3% of the ablation, $\rho_{\text{blocks}}(0.03)$ (R18) | −0.81 | −0.55 |
| slope ratio $\Lambda = b(0.03)/b(1)$, linear if in [0.5, 2] (R18) | 1.25 | 0.92 |
| head against norm-matched random rotation, $S$ (R18c) | −0.33, p = 0.004: **specific** | −0.13, p = 0.082: inconclusive |

The counterweight is already present at 3% of the ablation, with a nearly constant slope, which argues against saturation as its source. In induction the head's own perturbation is opposed more than random perturbations of the same size at the same head.

### 6. What failed

16 of the 42 preregistered predictions failed, among them: a second-order expansion of the dropout loss (off by 44%), a monotone dependence on the dropout rate, label noise as a source of counterweights, residual dropout lowering the block term, depth or task diversity lowering the block coupling, and all three predictions of a direct test of a denoising account (round R28: compensation 0.97 off the clean manifold against 1.02 along it). An unregistered pilot on Pythia-70M found no selective opposition to training-like perturbations of a head.

The full list, with the outcome of each prediction, is in **[`docs/LEDGER.md`](docs/LEDGER.md)**.

## A correction we made to our own method

The two-path rounds before R29 picked the four units with the largest damage **after** downstream recomputation. A unit whose downstream path opposes its ablation lowers its own damage under that rule, so the rule favours relays. A post hoc check with neutral rules (largest frozen damage; all units weighted by frozen damage) keeps every direction and the shared-versus-independent dissociation (shared dropout, multiplicative and additive noise on the layer: 10/10 counterweights under both neutral rules). Two weaker statements do not survive: the no-noise baseline is near zero rather than a relay, and noise correlated across units gives counterweights as well, so the requirement of independence across units (H26.2, H26.3) rests on the selection rule. The Pythia rounds select heads by frozen damage and R29 uses all units, so neither is affected.

<details>
<summary><b>Effect of the selection rule, per arm</b></summary>
<p align="center">
  <img src="docs/figures/selection_rule_sensitivity.png" width="720" alt="Median coupling under the registered and the neutral unit-selection rule">
</p>
<p align="center"><sub>Median per-seed coupling under the registered rule (grey) and the neutral rule averaging all units weighted by frozen damage (coloured), over deterministic retrainings of the original networks. Not preregistered.</sub></p>
</details>

## The experiments

| round | question | setting | predictions | runs on |
|---|---|---|---|---|
| R12 | dropout versus label noise | two-path MLP | H1, H2 | CPU, 75 s |
| R13 | where the noise sits; training dynamics | two-path MLP | H3–H5 | CPU, 3 min |
| R14 | normalization versus blocks | 3-layer transformers, induction | T1–T3 | CPU, 57 min |
| R15 | predictability of a unit and its opposition | two-path MLP | D | CPU, 66 s |
| R16 | depth and task diversity | 3- and 6-layer transformers | U1–U3 | CPU, 22 min |
| R17 | block coupling across Pythia sizes and training | Pythia 14M–1.4B | H17.1–H17.5 | GPU |
| R18 | first order or curvature: dose test | Pythia 160M–1.4B | H18.1, H18.2 | GPU |
| R18c | head-specific or generic | Pythia 160M–1.4B | H18c.1 | GPU |
| R23 | shared versus independent draws | two-path MLP | H23.1, H23.2 | CPU, 3 min |
| R24 | shared versus split DropHead mask | 3-layer transformers | H24.1, H24.2 | CPU, 50 min |
| R25 | minibatch and weight noise | two-path MLP | H25.1, H25.2 | CPU, 2 min |
| R26 | unit-specific versus low-rank shared noise; selection check | two-path MLP | H26.2, H26.3 | CPU, 3 min |
| R28 | direct test of a denoising account | two-path MLP | H28.1–H28.4 | CPU, 3 min |
| R29 | sum and difference penalties, initial split | two-path MLP, linear and tanh | H29.1–H29.4 | CPU, 4 min |
| R30 | training-like perturbations of a head (unregistered pilot) | Pythia-70M | none | GPU |

P0–P2 in the ledger were tested in rounds before R12, which are not part of this package. Each round's protocol is in `frozen/protocols/`, its code in `frozen/experiments/`, its outputs in `results/`; `rcpaper list` shows the exact files.

## Why the results can be checked

```mermaid
flowchart LR
    P["frozen/protocols<br/>hypotheses, frozen before each run"] -.->|SHA-256 in registry| R[(registry)]
    E["frozen/experiments<br/>code as run"] -.->|SHA-256 in registry| R
    E -->|rcpaper run| S["results/<br/>stored outputs"]
    S -->|rcpaper post| A["frozen/analysis"]
    A --> T["paper/tables<br/>paper/figures"]
    S -. rcpaper compare .- X["re-run outputs"]
```

| check | command | status |
|---|---|---|
| frozen code, protocols and results are unchanged | `rcpaper hashes` | 81 files, 4 manifests; all 17 SHA-256 values written in the research registry resolve to files here, 6 of them through the map in `registry/REDACTION.md` |
| re-running the experiments gives the stored results | `rcpaper run` then `rcpaper compare` | all 16 CPU experiments re-run on a different machine and software stack: every value within 1e-6 + 1e-4·\|x\|, every verdict identical, 10 of them bit-identical |
| the paper's tables and figures come from the stored results | `rcpaper post` | 16 of 17 tables byte-identical (the ledger is written by hand); 4 of 5 figures with identical drawing commands; the fifth with bit-identical plotted values |
| numbers written in the prose match the results | `rcpaper claims` | 8 groups of post hoc numbers recomputed from `results/`; an audit of all 263 numbers in the prose is in the reproduction log |
| the package itself is correct | `pytest` | hash manifests, isolated runner, comparison rules, smoke test of every CPU experiment, regeneration of every table |

Full numbers, machines and the known differences are in [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md). Where each result file came from is in [`results/PROVENANCE.md`](results/PROVENANCE.md).

## Quick start

Python 3.10 or newer.

**Linux / macOS**

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev,figures]"
.venv/bin/python -m rcpaper hashes
.venv/bin/python -m pytest -q -m "not slow"
.venv/bin/python -m rcpaper post
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev,figures]"
.venv\Scripts\python -m rcpaper hashes
.venv\Scripts\python -m pytest -q -m "not slow"
.venv\Scripts\python -m rcpaper post
```

Expected: four `ok` lines from `hashes`, every test passing, and every table reported `identical` (on Windows `identical (eol)`, because the scripts write Windows line endings).

## Commands

| command | what it does | time |
|---|---|---|
| `rcpaper list` | experiments and analysis steps, with their inputs and outputs | instant |
| `rcpaper hashes` | checks the four `SHA256SUMS` manifests and the registry | seconds |
| `rcpaper claims` | recomputes the numbers stated in the paper's prose that are not in a table | seconds |
| `rcpaper post` | regenerates every table, figure and summary from `results/` and compares them with `paper/` | about 1 minute |
| `rcpaper readme` | draws the README figures that are not in the paper and writes `docs/LEDGER.md` (the paper figures shown here are the PNG copies written by `rcpaper post`) | seconds |
| `rcpaper run --smoke` | self-test or import check of every CPU experiment | about 1 minute |
| `rcpaper run NAME … --out DIR` | runs experiments in isolated work folders; results, logs and one JSON record per run go to `DIR` | see the table of experiments |
| `rcpaper run --device cpu --out build/rerun` | re-runs every CPU experiment | about 2 h 35 min on 2 CPU cores |
| `rcpaper compare --rerun build/rerun` | compares re-run results with the stored ones | seconds |
| `rcpaper run --device gpu` | re-runs the Pythia experiments | GPU and the Hugging Face checkpoints; days |

`make test`, `make smoke`, `make reproduce` and `make reproduce-gpu` wrap the same commands.

## Repository layout

```
frozen/experiments/   experiment scripts, byte-identical to the versions that were run
frozen/analysis/      scripts that turn result files into the paper's tables and figures
frozen/protocols/     the protocols, frozen before each confirmatory run
results/              every result file the paper is built from
registry/             dated research log with the SHA-256 of each frozen file, and REDACTION.md
src/rcpaper/          runner, hash checks, comparisons and README figures
tests/                tests of the package
paper/                LaTeX sources; tables and figures are regenerated by rcpaper post
docs/                 reproduction log, ledger of predictions and README figures
```

Files under `frozen/`, `results/` and `registry/` are never edited. The public copies of the frozen files differ from the originals only in reviewer labels and local paths; `registry/REDACTION.md` lists both hashes for each changed file. Git is told not to touch their line endings (`.gitattributes`), so their hashes hold on every operating system.

**How the frozen scripts are run.** Each run happens in its own work folder, `DIR/work/NAME/`, holding unchanged copies of `frozen/`. The earliest scripts (R12 to R16) write to a fixed absolute path; for those, the runner replaces that one path in the work copy of the entry script only and records the number of replacements and both SHA-256 values in the run record. Imported modules are never changed, so hash checks inside the scripts themselves (for example `round29v5.py --run`) still pass.

**Precision.** Pythia measurements run in fp32 with eager attention. bf16 and fp16 changed Pythia-160M losses by 0.4 to 0.9 nats or gave NaN, and one GPU attention backend computed wrong gradients. The Pythia scripts default to fp32 and eager attention and record the attention setting in every run; the `relaycw` library refuses any other setting.

**Related.** The instrument itself is packaged separately as the library `relaycw` ([mohamed-bal/relay-counterweight](https://github.com/mohamed-bal/relay-counterweight)).

## Citation

```bibtex
@misc{bal2026relay,
  title  = {Relay or Counterweight? Downstream Responses to Hidden-Unit and Attention-Head Ablation},
  author = {Bal, Mohamed Abdessalem},
  year   = {2026},
  note   = {Code and data: https://github.com/mohamed-bal/relay-or-counterweight-paper}
}
```

## License

MIT; see [`LICENSE`](LICENSE).
