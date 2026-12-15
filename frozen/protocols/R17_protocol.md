# R17 — Pythia sweep: where and when do learned (block-level) counterweights appear? (frozen 2026-10-28, before any run on a real checkpoint)

Status: FROZEN. No Pythia checkpoint has been loaded by anyone in this project before this file was written. The code (`round17_pythia.py`, `round17_analyse.py`) was exercised only on randomly initialised tiny GPT-NeoX models built from a config in the cloud sandbox (`--selftest`), and on a synthetic results file to test the analysis code paths. No outcome of any hypothesis below has been observed. Novelty label for everything in this round: NOVELTY NOT YET VERIFIED.

## 1. Motivation
R14/R16: in small transformers trained from scratch without dropout, the per-example counterweight to a head ablation is entirely the final LayerNorm; the blocks contribute a mean shift with rho_blocks ≈ 0, and depth and task diversity push the blocks toward per-example relays. Ahmad et al. (2610.02173): in 7–9B instruct models renormalisation explains at most 4.5% of recruitment, so their counterweights are learned. This round locates, in one public no-dropout model family, the size and the training time at which a learned block-level counterweight appears, and asks whether it is per-example or a mean shift.

## 2. Prior work that already covers part of this (read before this protocol; cite, do not claim)
- Within Noise, "Trophic Cascades in a Transformer" (Sep 2026, blog): IOI, joint mean-ablation of the top-3 heads by positive direct effect, compensation c = 1 − TE/DE on the mean logit difference. Pythia-160M final 0.269 (LN share 0.15); Pythia-410M final 0.411 (LN share 0.03); Pythia-1.4B 0.009 (CI includes 0). Pythia-410M trajectory: −0.87 at step 4000, −0.42 at 8000, +0.06 at 16000, ≈ +0.4 from 32000 on. => Learned (non-LN) MEAN compensation in IOI at 160M/410M, and an early amplification phase, are ALREADY REPORTED (single run, mean-based, joint ablation).
- Kanikona Labs, "Weight-Identifiable Antipodal GELU Populations Mediate Compensating Responses in Pythia" (8 Sep 2026, blog): compensating GELU populations after source-head ablation in Pythia-70M/160M (deduped), sixteen runs incl. 15 PolyPythias, trajectories 8k–143k; LN not cleanly separated. => Learned compensation already exists at 70M–160M in some form. Read only through a summary so far; FULL TEXT READ REQUIRED before any claim.
- Rushing & Nanda (2402.15390): LN ≈ 30% of direct-effect self-repair in Pythia-160M (top-2% tokens).
- Ahmad et al. (2610.02173); Hydra (2307.15771); CoAx (2607.01940); PolyPythias (van der Wal et al., ICLR 2025, 2503.09543); Pythia (Biderman et al. 2023, 2304.01373); IOI (Wang et al. 2023, 2211.00593).

What this round can add beyond them (if anything): (a) the exact per-example split r = r_LN + r_blocks with the bounded readout rho, separating a per-example counterweight from a mean shift — the distinction R16 showed is decisive in small models and that a mean-based compensation score cannot make; (b) seed-level replication across five sizes using the PolyPythias (10 runs per size); (c) two tasks (induction, IOI); (d) single-head ablations selected without reference to the response.

## 3. Models and plan
All models are GPT-NeoX (parallel attention+MLP residual, final LayerNorm, untied unembedding), loaded from HuggingFace in float32 with `revision="step<N>"`.
- Tier A (confirmatory, size axis): step 143000 of `EleutherAI/pythia-{14m,31m,70m,160m,410m}` and `...-seed1` … `-seed9` (10 runs per size, 50 runs), plus `pythia-1b` and `pythia-1.4b` (one run each, descriptive only).
- Tier B (confirmatory, time axis): `pythia-{160m,410m}`, `-seed1`, `-seed2` at steps 0, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000.
- Tier C (exploratory): `pythia-70m`, `-seed1`, `-seed2` on the Tier-B grid; `pythia-1.4b` at 1000, 4000, 16000, 64000, 143000.
Order: A, then B, then C. A repo/revision that fails to download is logged as `missing` and never substituted. The dropout fields of every config are recorded; any run with nonzero dropout is reported and excluded from no-dropout statements.

## 4. Data (identical token ids for every model; sha256 of all ids written to the results header)
- BOS = `<|endoftext|>` prepended to every sequence.
- Induction: 24 tokens uniform on ids [1000, 20000), repeated once (length 49). Readout positions 25…47, i.e. only positions whose next token is inducible (the first token of the second copy is excluded, unlike R14). y = logit(correct) − mean logit over the tokenizer vocabulary. Splits: selection 32 sequences, means 128, evaluation 64 (1472 readout samples).
- IOI: 6 base templates × {ABBA, BABA} = 12 templates (Wang et al. style), fillers restricted to names/places/objects that are a single token with a leading space; the realised lists are written to the header. y = logit(IO) − logit(S) at the last position. Per template: selection 8, means 24, evaluation 24 prompts (288 evaluation prompts).
- Splits are drawn from independent generator streams (seed 17).

## 5. Instrument (as in the paper, adapted to parallel residual)
Ablation = mean ablation of a head's pre-projection output z_h, per position (per template for IOI), mean over the means split. Passes per head set A:
- clean; frozen (direct effect only: resid + Σ_A W_O,h (z̄_h − z_h), final-LN mean and sd held at clean); sigma-frozen (same residual, LN mean recomputed, sd held at clean); lnlive (same residual, LN recomputed); full (everything recomputed).
- d = y_frozen − y_clean; r = y_full − y_frozen = r_LN + r_blocks; r_LN = r_LN,mu + r_LN,sigma (exploratory split).
- Per head: rho = corr(d, r), rho_LN, rho_blocks, c_dr, c_dr_ln, c_dr_ln_mu, c_dr_ln_sigma, c_dr_blocks, means, kappa, damage_frozen = E[d²]/Var(y_clean).
Raw checkpoint parameterisation only (no LN folding or weight centering), because frozen-statistic passes are not invariant to writing-weight centering.

## 6. Component selection (changed from R14, decided before data)
Eligible: all heads of layers 0 … L−2. Top-8 by direct-effect damage E[d²] on the selection split (computed analytically from one clean pass). Reason for the change: R14 selected by total damage E[(d+r)²], which down-weights heads whose response opposes them and therefore biases selection toward relays; E[d²] does not depend on r. Heads with damage_frozen < 1e-3 are excluded from the run statistic; a run with fewer than 4 remaining heads is out of domain for that task.
Joint arm (replication of Within Noise): the 3 heads with the largest −E[d] (largest positive mean direct contribution to y) ablated together; comp_mean = −E[r]/E[d] = 1 − TE/DE; LN share = E[r_LN]/E[r]; 95% bootstrap CI (1000 resamples over prompts / sequences).

## 7. Gates (nothing is read from a run that fails a pipeline gate)
- G0 statistic: synthetic r = −αd, +αd, 0 at α ∈ {0.25, 0.5, 0.75, 1} must read −1, +1, 0; rerun at the start of every invocation.
- G1 parity: frozen-LN readout of the clean residual equals the module's LN readout, max |err| ≤ tol, tol = 1e-3·(1 + sd(y_clean)).
- G2 bookkeeping: for every measured head set, a forward pass with the heads ablated and every later write clamped to clean reproduces y_lnlive, max |err| ≤ tol.
- G3 structural null (parallel residual only): for heads 0 and H−1 of the last layer, r_blocks ≡ 0 to within 1e-3·(1 + sd).
- Competence gate (per task, not a pipeline gate): induction top-1 accuracy at readout positions ≥ 0.5; IOI fraction of prompts with y > 0 ≥ 0.75. Runs below it are reported and excluded from confirmatory tests.
Selftest evidence (random tiny GPT-NeoX, 4 layers, parallel and sequential, weight scale 1 and 8): G1/G2 errors ≤ 1.2e-6; G3 ≤ 9.5e-7 in parallel models and 1e-2 to 2e-1 in sequential models (the null correctly fails where the last MLP reads the head); deliberately skipping one clamped layer raises the bookkeeping error to 1.4e-2 – 2.6e-1, so G2 is sensitive. These are pipeline checks only; no constructed relay/counterweight exists for this architecture (limitation).

## 8. Run-level statistic
For each (run, checkpoint, task): the median over in-domain selected heads of each per-head quantity; share_ln = Σ E[d r_LN] / Σ E[d r] over those heads, defined only when Σ E[d r] < 0. The run is the unit of analysis.

## 9. Hypotheses and decision rules
- H17.1 (replication anchor). Joint top-3, IOI, original runs at step 143000: comp_mean > 0 with CI lower bound > 0 at 160M and at 410M, and LN share < 0.25 at 410M => REPLICATED; otherwise NOT REPLICATED (the paper must then discuss the difference; other hypotheses are still read). 1B and 1.4B descriptive.
- H17.2 (primary: per-example or mean shift). Cell = (size, task) at step 143000, gated runs (≥ 6 required). Verdicts, in this order:
  PER-EXAMPLE COUNTERWEIGHT: median rho_blocks ≤ −0.1 and Wilcoxon signed-rank (less) p < 0.05;
  PER-EXAMPLE RELAY: median ≥ +0.1 and Wilcoxon (greater) p < 0.05;
  MEAN-SHIFT COUNTERWEIGHT: |median rho_blocks| < 0.1, median c_dr_blocks < 0, Wilcoxon (less) on c_dr_blocks p < 0.05;
  MEAN-SHIFT RELAY: |median rho_blocks| < 0.1, median c_dr_blocks > 0, Wilcoxon (greater) p < 0.05 (the R14/R16 small-model pattern);
  otherwise INCONCLUSIVE. Primary cell: (410M, IOI). Prediction: PER-EXAMPLE COUNTERWEIGHT. All other cells are secondary and reported.
- H17.3 (size). Per task, over gated runs of 14M–410M at step 143000: Spearman(log10 params, rho_blocks) < 0, one-sided permutation p (10 000 permutations, seed 17), Holm across the two tasks, adjusted p < 0.05 => SUPPORTED. Descriptive: emergence size = smallest size from which every larger size (within 14M–410M) has ≥ 8 gated runs with rho_blocks < 0.
- H17.4 (time; relay first). Tier B, 6 trajectories per task (2 sizes × 3 runs), checkpoints ≥ 512 that pass the gates. T-a: rho_blocks(final) < rho_blocks(earliest gated). T-b: rho_blocks(earliest gated) > 0. Each SUPPORTED if ≥ 5/6 trajectories satisfy it; if only 4–5 are evaluable, all must satisfy it; fewer than 4 => INSUFFICIENT. Step 0 is descriptive.
- H17.5 (LN share falls with size). Per task, gated runs of 14M–410M with defined share_ln: Spearman(log10 params, share_ln) < 0, one-sided permutation p, Holm across tasks, adjusted p < 0.05.
- Exploratory (labelled as such in any write-up): 1B/1.4B; mu vs sigma parts of r_LN; per-layer distribution of rho_blocks; agreement of rho and c_dr per head; Tier C; step 0.

## 10. What the outcomes mean
- H17.2 PER-EXAMPLE COUNTERWEIGHT: learned counterweights at scale are input-specific, unlike every small model in R14/R16; the transition is then located by H17.3/H17.4.
- H17.2 MEAN-SHIFT (either sign): the mean compensation reported for Pythia is not input-specific at the block level; per-example opposition would remain LN-only even at 410M, and the 7–9B counterweights of 2610.02173 need a further ingredient.
- H17.3/H17.5 failing with H17.2 positive: the counterweight is present across sizes, so size is not the switch (training data and length remain).
None of the outcomes is a priority claim until the full-text gate on Kanikona (Sep 2026) and Within Noise and a forward-citation sweep of 2610.02173 are done.

## 11. Execution
`python round17_pythia.py --selftest`, then `--tier A`, then `--tier B`, then optionally `--tier C`; results append to `results/round17_pythia.jsonl` (resumable; finished (repo, step) pairs are skipped). `--purge-cache` removes each revision from the HF cache after it is measured. `python round17_analyse.py` writes `results/round17_summary.json` and `paper/tables/tab_r17_size.tex`, `tab_r17_time.tex`. Download estimate (assumes about 2 bytes per parameter; not verified per repo): Tier A ≈ 19 GB, Tier B ≈ 30 GB, Tier C ≈ 15 GB. No criterion in this file is edited after the first real run; deviations are appended below with a date.

## 12. Deviations
- 2026-10-28, before any real run: execution-only additions to round17_pythia.py — `--attn` (default `eager`, recorded per run) for identical attention arithmetic across CUDA/ROCm/CPU, and `--env` (prints the environment and checks fp32 matmul against fp64 on CPU, rel. error < 1e-5). Target machine: AMD Radeon RX 7700-class GPU via ROCm 7.2.1 on Windows. No change to data, instrument, selection, gates or decision rules.
- 2026-10-28, during Tier A, after 25 completed runs (pythia-14m ×10, 31m ×10, 70m original + seed1–4); the 26th (70m-seed5) crashed. Facts only; no hypothesis has been evaluated (`round17_analyse.py` not run).
  (a) Crash: "memory allocation of 31940216 bytes failed" inside the HF download library while transformers' background safetensors auto-conversion threads (started after a `.bin` checkpoint is loaded) were downloading files not used by the run. The weights used were the requested revision's files (resolution happens before the thread starts). Fix in code: `DISABLE_SAFETENSORS_CONVERSION=1`; `--purge-cache` now removes every cached revision of the repo; the revision commit sha is recorded via `HfApi().model_info` (`config._commit_hash` was None under transformers 5.21).
  (b) Gate-level observation on the induction readout: y_clean sd was 37–292 in 21/25 runs and 3.5–7.8 in 4/25 (means 10–40), so damage_frozen = E[d²]/Var(y_clean) fell below the 1e-3 floor and 21/25 induction run statistics are out of domain. Cause to be diagnosed with `round17_diag_induction.py` (distribution of the per-sample margin, outlier targets, unembedding norms) before any change. IOI is unaffected (sd 1.3–2.2). All 25 runs fail the IOI competence gate (accuracy 0.20–0.66), as expected for 14M–70M. Tier A is paused until the diagnosis is filed and any amendment to the induction readout is frozen here; the 25 IOI records stand as recorded.
- 2026-10-28, diagnosis (`round17_diag_induction.py`, pythia-14m and pythia-14m-seed6 at step 143000, `results/round17_diag_induction.json`). pythia-14m: margin sd 4.12, top-1% of samples carry 14.1% of the variance. pythia-14m-seed6: sd 292, top-1% carry 99.0%; median margin 54.7 but minimum −3533. Every large outlier is a position whose target is a whitespace-run token (e.g. ids 9219, 3059, 12849, 8044, 3893); at those positions the correct-token logit is ≈128 while the mean logit over the vocabulary is ≈3650. In seed6 the unembedding rows of these tokens have norm 0.28 against a vocabulary median of 5.82 (pythia-14m: 0.20 against 0.38). Reading: the uniform id range [1000, 20000) includes tokens whose embeddings are degenerate in some runs; when such a token is copied in context, the final residual is driven into a regime with logits in the thousands, and the margin is then dominated by the mean-logit term. This is a defect of the frozen data design, not of the instrument.

## 13. Amendment A (frozen 2026-10-28, after the diagnosis above and before any run under it)
What had been seen before this amendment: the console output of the 25 runs listed above, including run-level rho, rho_blocks and joint compensation, and the diagnosis. None of those runs passes the IOI competence gate, 21/25 induction statistics were out of domain, and `round17_analyse.py` has not been run, so no hypothesis cell has been evaluated.
- A1 (induction data). The induction task is replaced by `induction_w`: tokens are drawn uniformly from the ids in [1000, 20000) whose decoded string matches `^ [a-z]{3,}$` (a leading space and three or more lowercase letters) and re-encodes to exactly that one id. The pool is fixed by the tokenizer, identical for every model, and its size and sha256 are written to the results header. Everything else (length, readout positions, splits, seeds) is unchanged. All induction parts of H17.2–H17.5 are read on `induction_w`. The old `induction` records are archived in `results/round17_pythia.jsonl`, reported as a failed readout, and never analysed.
- A2 (tail gate, both tasks). For each run and task, the share of the variance of y_clean carried by its top 1% of samples must be ≤ 0.5; otherwise the run is excluded from confirmatory tests for that task and reported. Reference values under the old readout: 0.141 (pythia-14m) and 0.990 (pythia-14m-seed6).
- A3 (execution). Tier A restarts from the beginning into a new file, `results/round17_pythia_v2.jsonl`, so that every analysed record carries the tail gate and the per-task data hashes. IOI data are byte-identical to the original design (checked against the pre-amendment code), so IOI results are expected to reproduce those already printed.
No hypothesis, prediction, threshold or decision rule in Section 9 changes.

## 14. Deviations after Amendment A
- 2026-10-28, Tier A (v2) completed for all 50 runs of 14M–410M (100 records, every pipeline gate passed, pool 7965 word tokens, task hashes identical across both invocations). At job 51 (pythia-1b) the process died again with a memory-allocation failure inside the download library while it reconstructed a 4.05 GB file with the Xet backend. Execution-only change: `HF_HUB_DISABLE_XET=1` (plain HTTP download) set by the script. Whether system RAM or the Xet buffers caused it is not established. 1B and 1.4B are descriptive only and are still to run.
- 2026-10-28, after pythia-1b: pythia-1.4b failed to load with MemoryError (host RAM) and was logged as `missing`; Tier B then completed 160M original steps 0/512/1000 before the computer powered off (step 2000 logged `missing` with an OSError at shutdown). The results file was checked afterwards: 114 well-formed lines, no truncation. Execution-only change: when `accelerate` is installed, weights are loaded straight to the GPU (`device_map`), recorded per run as `load_device_map`. On a test model the two loading paths give bit-identical readouts. `missing` jobs are retried on the next invocation.
- 2026-10-28, after Tier B: both `missing` jobs reran successfully. The per-run field `load_device_map` was computed from `hf_device_map`, which stays unset for a single-device map, so it reads False for the 104 records loaded through `device_map`; the script now records whether `accelerate` was available. Every invocation since the move to D: printed "offload-arch failed" because the venv's launcher still points at the old C: path; all pipeline gates passed regardless.

