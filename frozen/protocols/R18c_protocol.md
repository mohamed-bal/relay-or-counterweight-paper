# R18c — Is the Pythia block counterweight specific to the head's perturbation, or generic contraction of any perturbation? (frozen 2026-12-13, before any run)

Status: FROZEN. Code: `round18c_specific.py` (measurement), `round18c_analyse.py` (decision rules). Before freezing, both were run only on randomly initialised tiny GPT-NeoX models (parallel and sequential residual) and on synthetic result records. No Pythia checkpoint has been measured under this protocol. Novelty label: NOT YET VERIFIED.

## 1. Why
R17/R18 found per-example block counterweights (rho_blocks < 0, first order) in Pythia from 410M up. Haj Ahmed & Bandarkar (arXiv 2612.12529, abstract read) report that apparent self-repair after misrouting in MoE models is no larger than the shrinkage of same-size random noise. If the downstream network contracts *any* perturbation of the residual stream, a negative rho_blocks is a generic property of the network, not a response to what the head computes. R17 had no matched random control. This round adds it before any claim (STRATEGY_R19 §8).

## 2. Instrument
For each selected head (R17 selection rule, identical heads, data, tasks, gates), the head's z-perturbation e = z̄ − z (per example and position, mean ablation) is compared with control perturbations u added to the same head's z, through the same three passes (frozen-LN direct effect d, LN-live, full; r = r_LN + r_blocks):
- `mean` at α ∈ {0, 0.03, 1} (α = 1 reproduces R17/R18).
- `rot_n` (primary control): u = Q e with Q a random orthogonal dh × dh matrix (one Q per draw, shared across examples), rescaled per example and position so that ‖u W_O,hᵀ‖ = ‖e W_O,hᵀ‖. It keeps the norm of the write and the cross-example geometry of the perturbation, and changes only its direction.
- `gauss_n`: u i.i.d. Gaussian in the head's z-space, same per-position write norm.
- `rot_d`, `gauss_d`: the same draws, rescaled by one scalar per head so that E[d²] equals that of mean ablation (equal readout damage).
- K = 3 draws per control; seeds fixed (SEED = 1803, per chunk, head, control and draw).
Per head: S = rho_blocks(mean, α=1) − mean over draws of rho_blocks(control). Run statistic: median S over in-domain heads (damage_frozen ≥ 1e-3 under mean ablation).

## 3. Gates
- Pipeline: bookkeeping (clamped pass equals LN-live) for mean at α > 0 and for draw 0 of every control; linearity of d (α = 0.03 vs 1); zero-dose null; norm-match error ≤ 1e-4. tol = 1e-3 (1 + sd(y_clean)). Competence and tail gates as R17.
- G4 reproduction: for every (run, task) also in `round18_dose.jsonl`, selected heads identical and per-head rho_blocks(mean, 1) within 1e-3 of R18. Failure is reported, not dropped silently.
- Selftest (tiny random models, both residual layouts), passed before freezing: bookkeeping ≤ 1.9e-6; lin_d ≤ 4.5e-5; zero-dose 0; norm match ≤ 1.9e-7; R18 reproduction ≤ 8.4e-7; identity rotation reproduces mean ablation to ≤ 3e-17; damage matching ≤ 8e-7.

## 4. Plan
- Tier A (confirmatory): step 143000 of pythia-410m (original + seed1–9). Secondary: pythia-160m (original + seed1–9). Descriptive: pythia-1b, pythia-1.4b.
- Tier B (exploratory): pythia-410m, -seed1, -seed2 at steps 4000 and 16000 (relay phase and transition).

## 5. Hypotheses and decision rules (gated runs only; a cell needs ≥ 6 runs)
- H18c.1 (primary; cells 410M/ioi and 410M/induction_w; Holm over the two; control `rot_n`):
  - SPECIFIC: Wilcoxon one-sided (S < 0) Holm p < 0.05 and median S ≤ −0.2.
  - PARTIAL: Holm p < 0.05 and median S > −0.2 (a generic component plus a specific one).
  - GENERIC: not significant, bootstrap 95% CI of median S inside [−0.1, +0.1], and median rho_blocks(rot_n) ≤ −0.1 (random perturbations are opposed as much as the head's own).
  - otherwise INCONCLUSIVE.
- Prediction: SPECIFIC in both cells. Basis (weak): R17/R18 Tier B show a relay at step 4000 that becomes a counterweight later; a purely generic contraction would not change sign with training.
- Secondary (unadjusted, reported per cell): the same verdicts for gauss_n, rot_d, gauss_d in 410M, and for all four controls in 160M. Descriptive: 1B, 1.4B, Tier B, damage ratio control/mean.

## 6. What the outcomes mean
- SPECIFIC: the counterweight is a response to the head's own computation; the R17/R18 result can be stated as a learned, head-specific first-order coupling.
- GENERIC: the paper must say that block opposition in Pythia is generic contraction of residual perturbations at these heads; R19 then tests whether training noise changes the generic part, the specific part, or neither (its specificity readout is the same instrument).
- PARTIAL: both are present; report the split.

## 7. Execution
```
.\.venv\Scripts\python.exe round18c_specific.py --selftest
.\.venv\Scripts\python.exe round18c_specific.py --tier A --tier B --isolate
.\.venv\Scripts\python.exe round18c_analyse.py
```
Cost estimate (from R18's measured timings on the same machine, ≈ 1.6× R18 passes per head): 410M ≈ 6–7 min per checkpoint, 160M ≈ 2 min, 1B ≈ 17 min, 1.4B ≈ 27 min; Tier A + B ≈ 3.5–4.5 h plus downloads (models are already in the HF cache unless R18 was run with `--purge-cache`).

## 8. Deviations
- 2026-12-14: the first execution ran without --purge-cache; the HF cache filled drive D and the 8 jobs after 160M-seed9 (1B, 1.4B, Tier B) were logged `missing` (OSError 28). The frozen analysis was run on the 20 completed checkpoints (RESEARCH_REGISTRY §R18c.1). Execution-only fix: free disk space and rerun with --purge-cache; the completed jobs are skipped; no change to data, controls, gates or decision rules.
- 2026-12-14: in the rerun, the job that started at 02:15:44 (header record; by plan order pythia-1.4b@143000) stopped without writing a run, missing or error record; cause not recorded. The rerun was started again at 11:22:48 (1.4B in its own process, completed jobs skipped). `round18c_analyse.py` lists every `missing` record in the file, including the eight from the disk-full run whose jobs were later completed; the reported missing count must be read against the run records. Execution only; no change to data, controls, gates or decision rules.
