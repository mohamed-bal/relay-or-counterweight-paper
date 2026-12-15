# R18 — Is the Pythia block counterweight a first-order (learned linear) coupling or a higher-order (saturation/concavity) effect? (frozen 2026-10-28, before any run)

Status: FROZEN. Code: `round18_dose.py` (measurement), `round18_analyse.py` (decision rules). Both were run only on randomly initialised tiny GPT-NeoX models and on a synthetic results file before this protocol was frozen. No Pythia checkpoint has been measured under this protocol. Novelty label: NOT YET VERIFIED.

## 1. Why
R17 found per-example block counterweights (rho_blocks < 0) in Pythia from 410M up, after an early relay phase. Two different mechanisms give rho_blocks < 0:
- (L) a learned first-order coupling: the downstream Jacobian maps the head's perturbation onto an opposing direction (the affine dose law of Ahmad et al. 2610.02173 is of this kind);
- (Q) a higher-order effect: curvature of the downstream computation, e.g. saturation, or the "directional concavity" of the readout that Rohweder, Dutta & Gurevych (2603.06592) use to derive the Hydra effect.
R17 cannot tell them apart. Fact checked numerically before freezing (order gate below): for a purely quadratic response, corr(d, r) is exactly the same at every dose, so rho is blind to the order of the response.

## 2. Instrument
Dose ablation of one head: z_h -> z_h + α (z̄_h − z_h), α ∈ {0, 0.03, 0.1, 0.3, 1}. α = 1 is R17's mean ablation. Passes and split are R17's (frozen-LN direct effect d, LN-live, full; r = r_LN + r_blocks). Because the frozen pass is linear in the residual, d(α) = α d(1) exactly. Writing r_blocks(α) = α j + α² q + O(α³):
- centred slope b(α) = cov(d, r_blocks)/var(d) = b_1 + α b_2 + ...; b(α → 0) isolates the first-order coupling b_1;
- Λ = b(0.03)/b(1): ≈ 1 for a first-order response, ≈ 0.03 for a purely second-order one.
Per head we record rho, rho_LN, rho_blocks, c_dr terms and b, b_LN, b_blocks at every dose. Run statistic: median over R17's in-domain heads (damage_frozen ≥ 1e-3 at α = 1); selection rule, data, tasks (`induction_w`, `ioi`), gates and seeds identical to R17 after Amendment A.

## 3. Gates
- G0 order gate (synthetic, every invocation): a linear response must give Λ = 1 ± 0.02; a quadratic response must give Λ = 0.03 ± 0.005 with rho identical across doses (to 1e-9). Passed in development: Λ_lin 1.000, Λ_quad 0.0300, rho_quad −0.631 at every dose.
- G1 bookkeeping at every dose > 0 (as R17); G2 exact linearity of d: max |d(α)/α − d(1)| ≤ tol; G3 zero-dose null: the full pass at α = 0 reproduces clean, max error ≤ tol. tol = 1e-3 (1 + sd(y_clean)). Competence and tail gates as R17.
- G4 reproduction: for every (run, task) present in R17, the selected heads must be identical and run-level rho_blocks at α = 1 must match R17 within 1e-3. Failure is reported and the run is flagged, not dropped silently.
Selftest (tiny random models, parallel and sequential residual): G1 ≤ 1.4e-6, G2 ≤ 4.5e-5, G3 = 0, G4 diff ≤ 2.3e-7, heads identical.

## 4. Plan
- Tier A (confirmatory): step 143000 of pythia-160m and pythia-410m (original + seed1–9 each) and pythia-1b, pythia-1.4b (descriptive).
- Tier B (exploratory): pythia-410m, -seed1, -seed2 at steps 4000, 8000, 16000, 32000, 64000, 143000 — is the early relay first-order too?

## 5. Hypotheses and decision rules (gated runs only; a cell needs ≥ 6 runs)
- H18.1 (primary; cells 410M/ioi and 410M/induction_w, Holm over the two): FIRST-ORDER COUNTERWEIGHT if median rho_blocks(0.03) ≤ −0.1 and Wilcoxon one-sided (less) p on b_blocks(0.03) < 0.05 after Holm; otherwise NOT SHOWN. Prediction: FIRST-ORDER COUNTERWEIGHT in both cells.
- H18.2 (primary; same cells): over runs with b_blocks(1) < 0, median Λ in [0.5, 2] → LINEAR; < 0.5 → HIGHER-ORDER DOMINATED; > 2 → SMALL-DOSE DOMINANT. Bootstrap 95% CI of the median reported. Prediction: LINEAR (the affine dose law), against the concavity account, which predicts HIGHER-ORDER DOMINATED.
- Secondary: the same two verdicts for 160M (expected NOT SHOWN for IOI, given R17's INCONCLUSIVE); 1B and 1.4B descriptive; LN term (b_LN) descriptive; Tier B descriptive.

## 6. What the outcomes mean
- LINEAR + FIRST-ORDER: the counterweight is a learned linear coupling present in the network's Jacobian at the clean point; saturation is ruled out as its source for these heads. This is the result that would make the R17 finding a statement about learned couplings.
- HIGHER-ORDER DOMINATED: the per-example opposition seen in R17 is mostly curvature of downstream computation; R17's rho_blocks must then be reported as such, and the concavity account gains support.
- Mixed across tasks or sizes: reported per cell; no pooling.

## 7. Execution
`round18_dose.py --selftest`, then `--tier A --purge-cache`, then `--tier B --purge-cache`; `round18_analyse.py` writes `results/round18_summary.json` and `paper/tables/tab_r18_dose.tex`. Cost ≈ 4–5× an R17 run per model.

## 8. Deviations
- 2026-10-28, during Tier A (160M ×10 and 410M seed1–8 done): the computer powered off (System log: Kernel-Power 41 / 6008, no BugCheck 1001 — an abrupt stop, not a software crash; same pattern at 13:03 and on 27 Oct). pythia-410m original was logged `missing` with "The paging file is too small (os error 1455)" although the machine has 32 GB RAM and a 20 GB page file, so a memory build-up inside the long-running process is suspected but not established. One gate failure so far: 160M-seed9 induction_w fails G2 (lin_d 3.7e-3 above its tolerance; fp32 error amplified by 1/α at α = 0.03 is the likely cause, not established); the run is excluded as the frozen rule says. Execution-only changes: `--isolate` runs every job in a fresh process; process and system memory are logged per job. No change to data, doses, gates or decision rules. Nothing has been analysed.
- 2026-12-13 (recorded after the run, from `results/round18_dose.jsonl` and `results/round18_summary.json`):
  - Timing. Tier A stopped on 2026-10-28 after 18 checkpoints; the rest (410M original rerun, 410M-seed9, 1B, 1.4B) and all of Tier B ran on 2026-12-13, 46 days after the freeze. Between the two sessions the research folder was moved from C: to D: (`D:\genesis-research`). All 21 process headers record the same environment (Python 3.12.10, torch 2.9.1+rocm7.2.1, transformers 5.21.0, numpy 2.5.4, AMD RX 7700 XT, HIP 7.2.53211, eager attention), the same doses, the same task SHA-256 and a passing order gate G0. No interim analysis was made between the sessions (registry R17.7).
  - The 410M original at step 143000 (logged `missing`, error 1455, on 2026-10-28) was rerun on 2026-12-13 and passed every gate.
  - Tier B: pythia-410m-seed2 at step 32000 was logged `missing` on 2026-12-13 ("Can't load the model …", HF loading error; cause not established) and was rerun the same day after the other Tier B jobs; it passed every gate.
  - Consequence for the summary: `round18_analyse.py` lists every `missing` record in the file, including ones that were later rerun, so its final line "pipeline failures 1 missing 2" counts two records that have no gap behind them. All 74 planned run records (37 checkpoints × 2 tasks) are present. The analysis script was not changed.
  - Final gate outcomes at step 143000 (frozen rules, nothing re-decided): 160M induction_w loses 5 of 10 runs — the original (out of domain: 1 head above the damage threshold; tail share 0.98), seed3, seed4 and seed6 (tail gate), seed9 (G2, above) — so the cell has 5 gated runs, below the 6 required, and is INSUFFICIENT; R17 had 6 gated runs in this cell, the difference being seed9's G2 failure. 410M ioi loses seed4 to the competence gate (accuracy 0.62 < 0.75, as in R17). Λ is defined only for runs with b_blocks(1) < 0: this excludes 410M-seed4 in induction_w (b_blocks(1) = +0.074) and 410M-seed3 in ioi (+0.172), giving 9 and 8 runs for the Λ medians.
  - G4 (reproduction of R17): all 74 records match R17 (max |Δ rho_blocks(1)| = 2.7e-4 < 1e-3, selected heads identical).
- Interpretive note (not a deviation): Λ uses a finite difference at α = 0.03, not an exact JVP; G2 bounds the linearity error of d at this dose.
