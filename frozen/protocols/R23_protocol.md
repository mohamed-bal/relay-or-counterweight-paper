# R23 — Shared versus independent noise draws (frozen 2026-12-14, before any confirmatory run)

## Question
R12 and R13 showed, in two-path tanh networks y = v1ᵀh1 + v2ᵀtanh(W2 h1), that dropout or multiplicative Gaussian noise on h1 during training turns the coupling of an h1 unit to its downstream path from a relay (S > 0) into a counterweight (S < 0). In those runs the same noise draw reached both branches: the skip read v1ᵀ(m⊙h1) and the deep path read tanh(W2(m⊙h1)).

Reviewer A's gate-2 review (`ORIGINALITY_A_2.md`, S2) gives two readings that R12 and R13 cannot separate:
- **Site.** Noise on the layer that is later ablated is what matters, whatever reaches each branch.
- **Common perturbation.** To first order, a shared perturbation u of unit i changes the output by (a_i + g_i)u, where a_i is the skip weight and g_i the deep path's sensitivity. The expected penalty, proportional to (a_i + g_i)², contains the cross term 2a_i g_i, which rewards opposite signs. Independent draws of the same marginal law give a penalty proportional to a_i² + g_i², with no cross term.

This round separates the two readings by giving each branch its own draw.

## Instrument (unchanged from R13)
- Gate 0: the R12 calibration is rerun (constructed counterweight ρ ≤ −0.95, relay ρ ≥ +0.95, null exactly 0, at α ∈ {0.25, 0.5, 0.75, 1}). If it fails, nothing is run.
- Per seed, S is the mean of ρ = corr(d, r) over the top-4 h1 units by damage. Units are chosen on a selection split; mean ablation; evaluation on independent inputs. This is `round13_mechanism.measure`, called with evaluation-data index 100 + seed.
- There is no noise at evaluation.

## Training (as R13)
- Width 16, input dimension 8, fixed random teacher (`make_teacher`, seed 7777), 4096 training points.
- Batch 16, Adam at 3e-3, 3200 steps, tanh h1.
- 10 seeds per arm, s = 0..9. RNG bases 23000 (initialisation), 23100 (data), 23200 (masks) and 23300 (Gaussian). These are fresh seeds, disjoint from R12 and R13.
- Trajectories of S at steps {0, 200, 400, 800, 1600, 3200}.

## Arms
| Arm | Skip branch reads | Deep branch reads |
|---|---|---|
| NONE | h1 | h1 |
| DO_SHARED | m⊙h1/0.8 | the same m⊙h1/0.8 (= R13 DO) |
| DO_INDEP | m₁⊙h1/0.8 | m₂⊙h1/0.8, with m₁ and m₂ independent |
| DO_SKIP | m⊙h1/0.8 | h1 |
| DO_DEEP | h1 | m⊙h1/0.8 |
| MULT_SHARED | h1⊙(1+0.5ε) | the same (= R13 MULT) |
| MULT_INDEP | h1⊙(1+0.5ε₁) | h1⊙(1+0.5ε₂), with ε₁ and ε₂ independent |

- Dropout rate is 0.2. Masks are Bernoulli(0.8) per unit and per example.
- Within each arm, every noise factor has mean 1 and variance 0.25.

## Hypotheses and decision rules
Each rule is applied separately to the DO family (H23.1) and the MULT family (H23.2). Tests are Mann–Whitney on the 10 per-seed S values (scipy `mannwhitneyu`, default method). A seed counts as negative if S < 0.

- **Replication gate.** If fewer than 8/10 SHARED seeds are negative, the family is INCONCLUSIVE_NO_REPLICATION.
- **SHARING_NECESSARY** if both hold:
  - SHARED < INDEP, one-sided p < 0.01;
  - at most 5/10 INDEP seeds are negative.
- **SHARING_NOT_NECESSARY** if both hold:
  - at least 8/10 INDEP seeds are negative;
  - two-sided p ≥ 0.05 for SHARED vs INDEP.
- **INTERMEDIATE** otherwise.

Our prediction, from the cross-term argument, is SHARING_NECESSARY in both families. Either decisive outcome is reported as found.

- SHARING_NECESSARY supports the common-perturbation reading and narrows the paper's claim from "where noise enters" to "a perturbation shared by the paths that read the layer".
- SHARING_NOT_NECESSARY supports the site reading and rejects the cross-term account as the operative mechanism.

## Exploratory (no decision rule)
- DO_SKIP and DO_DEEP: medians, negative counts, and two-sided p against NONE.
- Clean fit (relative MSE on the clean training set), the norm of the skip weights ‖v1‖, and trajectories for every arm.

## Outcome handling
- Every arm and every seed is reported; no exclusion for its result.
- The protocol SHA-256 and script SHA-256 are written into the results file and into the registry before the run.
- One timing run (arm NONE, seed 99, outside the confirmatory seeds) was made before freezing, to estimate runtime: about 5 s per run, about 6 min in total. Its S value (+0.98) is not part of any test.
- Any deviation goes in §Deviations.

## Deviations
(none yet)
