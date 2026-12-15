# R25 — Gradient noise and weight noise as shared perturbations (frozen 2026-12-14, before any confirmatory run)

## Question
R23 (two-path networks) and R24 (small transformers) showed that a counterweight in the downstream path needs a training perturbation that reaches the direct path and the downstream path with one draw. Pythia was trained without dropout, yet its blocks become counterweights from 410M parameters.

A perturbation that is shared by construction, and present in every run, is noise in the weights that produce the ablated component. Minibatch gradient noise moves those weights, and every reader then sees the same change. This round asks two questions in two-path networks:
1. Does more minibatch gradient noise move the coupling toward a counterweight?
2. Does weight noise act like shared activation noise when it sits upstream of the ablated layer, and not when it sits on one reader?

## Instrument (as R13 and R23)
- Gate 0: the R12 calibration is rerun.
- S per seed is the mean ρ over the top-4 h1 units (`round13_mechanism.measure`, evaluation-data index 200 + seed). No noise at evaluation.

## Training
- Two-path tanh network y = v1ᵀh1 + v2ᵀtanh(W2 h1), width 16, input dimension 8, teacher `make_teacher` (seed 7777), 4096 training points.
- Adam at 3e-3, 3200 steps.
- 10 fresh seeds per arm, s = 0..9. RNG bases 25000 (initialisation), 25100 (data) and 25300 (noise).

## Arms
| Arm | Batch | Weight noise during training (forward pass only; the update applies to clean weights) |
|---|---|---|
| B16 | 16 | none (reference, as R13/R23 NONE) |
| B2 | 2 | none (more gradient noise) |
| B256 | 256 | none (less gradient noise) |
| WN_W1 | 16 | W1 and b1 multiplied elementwise by (1 + 0.5ε), fresh ε each step. This changes h1, which both paths read. |
| WN_V1 | 16 | v1 multiplied by (1 + 0.5ε): the direct path only |
| WN_W2 | 16 | W2 and b2 multiplied by (1 + 0.5ε): the downstream path only |

## Hypotheses
- **H25.1 (gradient noise).**
  - SGD_NOISE_SUFFICES if at least 8/10 B2 seeds are negative.
  - Otherwise SGD_NOISE_SHIFTS if B2 < B256 (one-sided Mann–Whitney p < 0.05) and the medians are ordered B2 < B16 < B256.
  - Otherwise NO_EFFECT.
  - Our expectation, stated before the run: no counterweight at batch 2. The B16 reference was a relay in 10/10 (R23) and 8/10 (R13) seeds. A shift is uncertain.
- **H25.2 (upstream weight noise).** SUPPORTED if all hold, otherwise NOT_SUPPORTED:
  - at least 8/10 WN_W1 seeds are negative, and WN_W1 < B16 with one-sided p < 0.01;
  - at most 5/10 WN_V1 seeds are negative;
  - at most 5/10 WN_W2 seeds are negative.
  - Our prediction: SUPPORTED.

## Reporting
- Every arm and every seed is reported, with clean fit (relative MSE).
- No arm is excluded for its result.
- The protocol and script SHA-256 are written into the results file and into the registry before the run.
- Timing runs before freezing: B2, B256 and WN_W1, seed 99, about 3–4 s each. Their S values were not printed or inspected, and they are not used.

## Scope
This is a two-path test only. A positive H25.1 would motivate the same test in the transformer lab (R24 setup) and then in Pythia-scale training. A negative H25.1 does not rule out gradient noise in large models, where noise scale, width and training length differ.

## Deviations
(none yet)
