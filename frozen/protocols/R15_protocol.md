# R15 — Denoising-decoder hypothesis, exploratory test (frozen 2026-10-27, before running)

Hypothesis D. Noise injected on a layer trains the downstream pathway to act as a denoiser of that layer: it learns to pull each unit back toward the value implied by the other units. A mean-ablation looks like a large noise event on one unit, so the denoiser opposes it. If D is right, the strength of opposition for unit i should grow with how predictable h_i is from the other units of the same layer.

Measure. In the R13 two-path setting (same seeds, same training), for every h1 unit i (all 16, not only the top 4): R2_i = held-out ridge R^2 of h_i from h_{-i}; c_dr_i and rho_i from mean-ablation of unit i (instrument as in R12/R13).

Prediction (exploratory, decision rule fixed now):
- In DO and MULT arms, per-seed Spearman(R2_i, c_dr_i) is negative in >= 8/10 seeds for each arm.
- In NONE, no consistent sign (negative in <= 7/10 seeds).
- Falsification of D in this setting: DO or MULT negative in <= 6/10 seeds.
