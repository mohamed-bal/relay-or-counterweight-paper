# R12 — Confirmatory protocol (frozen 2026-10-27, before any run)

Program: Relay or Counterweight? Training-time origins of downstream coupling sign.

## Instrument
Network: y = v1·h1 + v2·tanh(W2 h1) + c, h1 = tanh(W1 x), widths 16/16, d_in = 8. Teacher: fixed 4-unit tanh net (seed 7777).
Ablation: mean-ablation of one h1 unit (mean from an independent sample). d = y_frozen − y_clean, r = y_full − y_frozen.
Primary readout per unit: ρ = corr(d, r) ∈ [−1, 1]. ρ < 0 = counterweight (opposing coupling), ρ > 0 = relay.
Secondary: c_dr = E[dr]/E[d²], c_rr = E[r²]/E[d²], κ (only when damage_frozen ≥ 0.01).
Per-seed statistic S = mean ρ over the 4 h1 units with largest mean-ablation damage (selected on an independent split).
Units with c_rr < 1e-6 are scored ρ = 0 (no downstream response).

## Gate 0 — calibration (must pass or nothing below is read)
Hand-built COMP (r = −d by construction), AMP (r = d), NULL (no pathway), doses α ∈ {0.25, 0.5, 0.75, 1}.
Pass: COMP ρ ≤ −0.95, AMP ρ ≥ 0.95, NULL scored 0, at every dose.

## Arms (mini-batch 16, Adam 3e-3, 3200 steps, 10 independent seed-triples each)
- NONE: no dropout, clean labels.
- DO: dropout 0.2 on h1.
- LN-low: fresh Gaussian label noise each step, σ = 0.25·std(y), no dropout.
- LN-high: σ = 0.5·std(y), no dropout.

## Hypotheses and decision rules
- H1 (replication of R9): S < 0 in ≥ 8/10 DO seeds AND S > 0 in ≥ 8/10 NONE seeds; Mann–Whitney DO < NONE, p < 0.01.
- H2 (label-noise bet): S < 0 in ≥ 8/10 LN-high seeds. Partial support: LN-high median S below NONE median with Mann–Whitney p < 0.01 while sign criterion fails.
- H2 null: LN arms indistinguishable from NONE (p ≥ 0.05) → opposing couplings here are specific to structural (unit-dropping) noise, not to effective-drift noise in general.
- Matched performance reported per arm (clean rel-MSE on clean labels); no arm excluded for its outcome.

## Outcome handling
Every arm reported. Failure of H1 retracts the R9 signal. Failure of H2 is a constraint on the counterweight-origin question, not a program failure.
