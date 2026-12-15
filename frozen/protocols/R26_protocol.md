# R26 — Unit-specific versus correlated shared noise (frozen 2026-12-14, before any confirmatory run)

## Why this design, and what was dropped
A first R26 design (superposition: narrow h1 of 8 units against wide h1 of 64, on sparse features) was dropped before any coupling was computed.

A design pilot (seed 999, outside any confirmatory set) measured only representation and fit:
- both widths represented all 32 features, with similar fit (relative MSE 0.071 and 0.072);
- units were highly polysemantic in both (median 25 and 20 features per unit).

The width contrast therefore does not isolate superposition. The script `round26_superposition.py` is kept, unrun.

The existing data also raise a sharper question:
- In R13, input noise, which reaches h1 for both readers and so is shared, gave a near-perfect relay (+0.88).
- Dropout and multiplicative noise on h1 (R12, R13, R23) and weight noise on W1 (R25) gave counterweights.

One difference: input noise perturbs the h1 units together, along the directions of W1, while dropout, elementwise multiplicative noise and elementwise weight noise perturb each unit separately. Interference from superposition is also correlated across units. So the question that decides whether superposition can be the source has to come first: does a shared perturbation need to be unit-specific?

## Instrument and training (as R23)
- Gate 0 rerun.
- S is the mean ρ over the top-4 h1 units (`round13_mechanism.measure`, evaluation-data index 300 + seed).
- Two-path tanh network, width 16, input dimension 8, teacher seed 7777, 4096 training points, batch 16, Adam at 3e-3, 3200 steps.
- 10 fresh seeds per arm, s = 0..9. RNG bases 26000 (initialisation), 26100 (data), 26200 (mixing matrix) and 26300 (noise).

## Arms
All noise is multiplicative on h1, h1 ⊙ (1 + 0.5ε), and is seen by both paths (shared). ε ~ N(0, MMᵀ), with every row of M of unit norm, so each unit's noise has variance 1, as in R23's MULT_SHARED.

| Arm | M | Correlation across units |
|---|---|---|
| NONE | no noise | — |
| IND | identity (16 × 16) | none (= R23 MULT_SHARED) |
| LOWRANK | random 16 × 2, rows normalised, fixed per seed | rank 2 |
| FULLCOR | a column of ones | rank 1: one common factor for all units |

## Gate and hypotheses
- **Replication gate.** At least 8/10 IND seeds negative. If it fails, H26.2 and H26.3 are INCONCLUSIVE_NO_REPLICATION.
- **H26.2 (LOWRANK vs IND)** and **H26.3 (FULLCOR vs IND)**, each by Mann–Whitney:
  - UNIT_SPECIFIC_NEEDED if the arm > IND with one-sided p < 0.01 and at most 5/10 of its seeds are negative;
  - CORRELATION_IRRELEVANT if at least 8/10 of its seeds are negative and two-sided p ≥ 0.05;
  - INTERMEDIATE otherwise.
- Our prediction, from the R13 input-noise result: UNIT_SPECIFIC_NEEDED for both.
- Consequence for superposition: if this holds, interference that is correlated across units is not expected to produce counterweights by itself, and the superposition hypothesis needs a unit-specific mechanism.

## Reporting
- Every arm and seed is reported, with clean fit. No exclusions.
- The protocol and script SHA-256 are written into the results file and the registry before the run.

## Deviations
(none yet)
