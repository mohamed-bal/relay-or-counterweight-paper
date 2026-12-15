# R30 — Pythia-70M screen: opposition without protection? (DRAFT v1, 2026-12-15; not frozen, not run)

Status: draft for our own pilot, then Reviewer A review, then freeze. Nothing in §6 may change after the freeze entry in `RESEARCH_REGISTRY_R17.md`.

## 1. Source and question
- Design source: `REVIEW_A_R29v4.md` §5.2 ("proposed no-spend screen"). Where Reviewer A's text leaves a detail open, our choice is listed in §9.
- Toy result to carry over (R29v5, registry): in the toy, shared perturbations produce opposition between paths (C > 0) that rarely protects the output (K > 0 in 3/10 linear, 4/10 tanh).
- **Question.** In Pythia-70M, do later blocks oppose training-like perturbations of a head's write more than they oppose matched random perturbations with the same direct effect, and does that opposition protect the readout?
- A pass shows selectivity at these checkpoints. It says nothing causal about how training produced it (Reviewer A §5.2).

## 2. Model, checkpoints, compute
- `EleutherAI/pythia-70m` (original suite; 6 layers, 8 heads, parallel residual), revisions `step0`, `step1000`, `step10000`, `step143000`.
- For each checkpoint: the Hub commit SHA of the revision and a SHA-256 over all state-dict tensors (sorted names, fp32 bytes). The run stops if two checkpoints have identical tensors; the analysis is INCONCLUSIVE_GATE if a revision SHA is unknown or duplicated.
- Author's machine only, no spend. fp32, eager attention, TF32 off, `HF_HOME=D:\hf-cache`. Gradients and forward passes on the default device; a float64 CPU copy of each checkpoint is used for the precision gate.

## 3. Data
- Corpus: `data/r19_tokens.npy` (monology/pile-uncopyrighted, revision 3be90335…, Pythia tokenizer, EOS = 0 between documents; file SHA-256 2d55ae50…).
- Documents are the token runs between EOS tokens; only complete documents (ending with EOS) of at least 128 tokens are eligible. One window per document: its first 128 tokens.
- **Confirmatory block:** the last 256 eligible documents in file order. **Pilot block:** the 256 eligible documents before those. The blocks are disjoint.
- Within a block, the first 128 windows in file order are calibration, the last 128 are evaluation.
- The SHA-256 of the window array, the document indices and offsets are recorded.

## 4. Readout and decomposition
- Input: tokens 1–127 of a window; the prediction is token 128. All interventions act only at the last site (position 127).
- On the clean pass of each checkpoint, fix the true token t and the highest-scoring incorrect token u′ (over the tokenizer's vocabulary).
- Let R be the final pre-LayerNorm residual at the last site. With the clean final-LN scale σ and the centering operator P held fixed, the contrast y = LN(R)·(W_U[t] − W_U[u′]) is affine in R with row w = P(γ ⊙ (W_U[t] − W_U[u′]))/σ.
- A source-write change δ (a vector in residual space) is added to the output of the source block at the last site.
  - Direct effect **d = w·Δ**, with Δ the realised change of the block output (fp32 addition, differenced in float64).
  - Response **r = w·[(R_int − h_int) − (R_clean − h_clean)]**, with h the source-block output after the addition. This is w·[F(x + δ) − F(x)], the change carried by the later blocks only. For the last layer it is exactly 0 by construction.
  - Every intervention batch contains its own clean row; r is computed against it.
  - The full-LN term (actual LayerNorm recomputed) is reported separately: [y_LN(R_int) − y_LN(R_clean)] − (d + r).
- **C = −2X/(A + B₂)** (opposition) and **K = (−2X − B₂)/A** (protection: positive = less squared readout change than with the later blocks frozen), with A = Σd², B₂ = Σr², X = Σdr pooled as stated in §6.

## 5. Heads and interventions
- **Heads.** At step1000, on the calibration windows, for each layer 0–4 choose the head with the largest mean squared frozen direct change d when its last-site write is replaced by its calibration mean; ties go to the lower index. The same rule at layer 5 gives the structural-null head. These six heads are fixed for every checkpoint.
- **Mean ablation.** δ = W_O,h(z̄_h − z_h), with z the head's output before W_O at the last site and z̄ its mean over the calibration windows at that checkpoint.
- **Training-like directions.** 16 calibration minibatches of 8 windows in file order. For each, the gradient G_b of the mean next-token loss over the full 128-token windows with respect to every attention output matrix W_O. Center over the 16 minibatches. For evaluation window i and head h with output z_h,i: δ_b,i = −G̃_b[:, h] z_h,i.
  - Scale per b so that the RMS over evaluation windows of ‖δ_b,i‖ equals 10% of the RMS clean head-write norm ‖W_O,h z_h,i‖; doses a ∈ {±0.25, ±0.5, ±1}.
- **Matched rotations.** For each window, direction b and head: keep the component of δ along w and replace the orthogonal component by a Gaussian direction orthogonal to w with the same length. Direct effect and norm are equal by construction (checked < 10⁻⁹). Dose −1 uses the negated rotation. Mean ablation gets 16 rotations per window. Gaussian draws: rng SeedSequence(8401, step, layer, head) (pilot 9401). A pair with zero readout or zero orthogonal energy is uninformative and is dropped from both the gradient and the rotation sums.
- **Sensitivity set.** All 40 heads of layers 0–4: mean ablation and gradient doses ±1 (C and K only, no rotations).

## 6. Decisions (fixed at the freeze)
- Bootstrap: 10,000 resamples of the 128 evaluation documents, rng 8400 (pilot 9400). The same resample indices are used for every head, family and checkpoint.
- **H30.1 (primary screen).** At **both** step10000 and step143000:
  1. the advantage Δ = C(gradient, doses ±1) − C(rotation, doses ±1), each pooled over both signs, all 16 directions and all five heads before dividing, exceeds **0.10**;
  2. the 2.5th bootstrap percentile of Δ is > 0;
  3. Δ computed per head is > 0 in at least **4 of 5** heads;
  4. structural null: for the layer-5 head, RMS(r)/RMS(d) < 10⁻⁵ over mean ablation and gradient ±1, with RMS(d) > 0.
  - Verdict PASS if 1–3 hold at both checkpoints and 4 holds; FAIL if 4 holds and 1–3 fail at either checkpoint; INCONCLUSIVE_GATE if 4 or any gate of §7 fails.
- **H30.2 (secondary, the "not protection" question).** At step10000 and step143000, for mean ablation and for gradient ±1 separately, pooled over the five heads, with 95% bootstrap intervals:
  - OPPOSITION_WITHOUT_PROTECTION if the C interval is above 0 and the K interval is below 0;
  - OPPOSITION_WITH_PROTECTION if the C interval is above 0 and the K interval is above 0;
  - COOPERATION if the C interval is below 0;
  - UNRESOLVED otherwise.
  - Reported whatever H30.1 gives; it is a label, not a test with a stopping rule.
- Values are rounded to 12 decimals before comparison; strict inequalities; a tie fails.
- step0 and step1000 are descriptive (trajectory), as are per-head and per-dose C and K, the full-LN term, and the sensitivity set.

## 7. Gates
- In the run process, before any model is loaded: the selftest (§8) must pass.
- Per checkpoint:
  - **Path:** for the six heads on 4 evaluation windows, mean ablation through the head output z (replacing z_h at the last site before W_O) and through the block-output addition give the same d + r, relative error ≤ 10⁻³ of the direct RMS.
  - **Precision:** on 2 evaluation windows, for the six heads (mean ablation, gradient ±0.25 for b = 0, rotation +1 for b = 0), r on the run device in fp32 against a float64 CPU copy: max |Δr| ≤ 10⁻² of the float64 direct RMS.
  - **Rotation:** construction error ≤ 10⁻⁹.
  - Clean-row consistency and the centering of the gradients are recorded.
- Across checkpoints: revision SHAs known and distinct, tensors distinct, the same windows, the same heads.
- Confirmatory mode refuses to run unless the SHA-256 of `R30_protocol.md` and `round30_screen.py` equal `R30_hashes.json`, and refuses pilot-only options (`--limit-eval`, `--steps`, `--no-sens`).

## 8. Selftest (`round30_screen.py --selftest`, runs on a random tiny GPT-NeoX; no download)
- C and K formulas on planted pairs: r = −d gives C = 1, K = 1; r = −3d gives C = 0.6, K = −3; r = 0 gives 0, 0; r = d gives C = −1, K = −3.
- Window extraction: 256 complete documents, one window each, blocks disjoint, file order.
- Readout equals the logit contrast on the clean pass; the incorrect token differs from the true one.
- d + r equals the frozen-scale readout change; r = 0 exactly for the last layer and ≠ 0 for earlier layers; the clean row does not depend on batch composition.
- Rotation keeps direct effect and norm; rotation towards the original orthogonal part returns the original; zero orthogonal energy is flagged.
- Gradient directions are centered; dose +1 has the stated RMS.
- Path and precision gates on the tiny model.
- An end-to-end run over four tiny "checkpoints" reaches a verdict.
- Decision fixtures: PASS; FAIL on the margin, at one decision step, on head agreement and on the bootstrap lower bound; INCONCLUSIVE_GATE on the null, on rotation error, on duplicate tensors and on a missing checkpoint.

## 9. Choices made here where Reviewer A's text was open
1. Data: Pile documents from our R19 token file. **Pythia was trained on the Pile, so these windows are not held out from Pythia's training** (open question 1).
2. The incorrect token ranges over the tokenizer's vocabulary (`len(tokenizer)`), not the padded embedding rows.
3. "Centering operator held fixed" is read as P applied to the perturbed residual (the mean is recomputed, σ is not).
4. The calibration loss is the standard next-token loss over all 127 predictions of each 128-token window.
5. Dose scale: RMS over evaluation windows per direction b (window-to-window size differences are kept), not a per-window normalisation.
6. One rotation per (window, direction) for the gradient family; 16 per window for mean ablation.
7. d uses the realised fp32 change of the block output, so the last-layer null is exact; r is computed against an in-batch clean row.
8. H30.2 is our addition (Reviewer A proposed C and K by head with document resampling but no label rule).

## 10. Pilot (before any review)
- Run on the pilot block with rotation seed 9401 and bootstrap seed 9400; outputs go to `results/round30_screen_pilot*.jsonl`.
- First a smoke run (`--block pilot --limit-eval 4 --steps 1000`) for timing and gates, then the full pilot.
- The pilot must show: all gates pass on the real model; the structural null holds; the precision gate has margin; the runtime per checkpoint; and the observed Δ and C/K, so that the reachability of PASS and FAIL can be judged with the bootstrap width.
- The pilot uses the same checkpoints as the confirmatory run on disjoint documents, so its outcomes are informative about the confirmatory outcome. This is disclosed; the thresholds in §6 are not to be tuned on it except by a recorded amendment before the freeze.

## 11. Open questions for Reviewer A
1. Is a Pile window acceptable for this screen, or should the windows come from text published after Pythia's training data (and which source)?
2. Should H30.1 also require the gradient family to beat the mean-ablation rotations, or only its own rotations?
3. Is one rotation per (window, direction) enough, or should each direction get 16?
4. Is K at mean ablation (H30.2) the right test of "protection", given that the toy K was also defined for single-unit mean ablation?
