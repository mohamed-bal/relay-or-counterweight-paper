# PROJECT GENESIS — Registry section R17 (append to RESEARCH_REGISTRY.md after R16; kept as a separate file so the main registry text is never retyped)

## R17 — 2026-10-28 — Pythia sweep protocol frozen (R17_protocol.md). Code: round17_pythia.py, round17_analyse.py. NO REAL RUN YET.

Literature found in the pre-protocol gate (summaries only, full text pending):
 - Within Noise "Trophic Cascades" (Sep 2026): IOI joint top-3 mean compensation 1 − TE/DE: Pythia-160M 0.269 (LN share 0.15),
   410M 0.411 (LN share 0.03), 1.4B 0.009 (CI includes 0); 410M trajectory −0.87 (step 4000) → −0.42 (8000) → +0.06 (16000) → ≈+0.4 (≥32000).
   => learned (non-LN) MEAN compensation at 160M/410M and an early amplification phase are ALREADY REPORTED (one run, mean-based).
 - Kanikona Labs (8 Sep 2026): antipodal GELU populations mediate compensating responses in Pythia-70M/160M, 16 runs incl. PolyPythias,
   trajectories 8k–143k, LN not cleanly separated. FULL TEXT REQUIRED before any claim.
 - PolyPythias (2503.09543): pythia-{14m,31m,70m,160m,410m}-seed{1..9}, 154 checkpoints each (step0, log-spaced 1..512, 1000..143000).
Consequence: the open, testable residue is per-example (rho_blocks) vs mean-shift (c_dr_blocks) at the block level, at seed level.

Design: Tier A 50 runs (5 sizes × 10 runs, step 143000) + 1B, 1.4B descriptive; Tier B 160M/410M × 3 runs × 10 checkpoints; Tier C exploratory.
Tasks: induction (inducible positions only), IOI (12 templates). Selection changed from R14 (total damage) to direct-effect E[d²]
because total-damage selection is biased against counterweights; decided before data. Raw parameterisation (no LN folding / centering).
Hypotheses: H17.1 replication of Within Noise (joint top-3); H17.2 primary (410M, IOI) predicted PER-EXAMPLE COUNTERWEIGHT;
H17.3 rho_blocks falls with size; H17.4 relay-first in time; H17.5 LN share falls with size. Decision rules in the protocol.

Verification done (cloud, random tiny GPT-NeoX only, torch 2.14.1, transformers 5.21.0): selftest PASS — parity/bookkeeping ≤ 1.2e-6,
structural null ≤ 9.5e-7 (parallel) and correctly non-zero (1e-2–2e-1) in sequential models, bookkeeping gate sensitive to a skipped clamp
(1.4e-2–2.6e-1). Analysis script exercised on a synthetic results file (outcomes meaningless, discarded). NOT verified: loading of real
Pythia revisions (HF blocked in the cloud), runtime, download sizes, behaviour of older transformers versions on the user's machine.

## R17.1 — 2026-10-28 — First Tier-A pass stopped; induction readout defect; Amendment A frozen
- 25 runs completed (pythia-14m ×10, 31m ×10, 70m original + seed1–4) on AMD RX 7700 XT, ROCm 7.2.1, torch 2.9.1, transformers 5.21.0; all pipeline gates passed (largest bookkeeping error 9.8e-4, below each run's tolerance). Crash at run 26 inside the HF download library while transformers' background safetensors auto-conversion threads ran; fixed (DISABLE_SAFETENSORS_CONVERSION, full-repo purge, commit sha via HfApi).
- Induction readout defect: margin sd 37–292 in 21/25 runs; diagnosis shows outliers at targets that are whitespace-run tokens with degenerate unembeddings (norm 0.28 vs median 5.82 in pythia-14m-seed6), where mean logits reach ≈3650. Amendment A: word-token pool for induction (`induction_w`), tail gate (top-1% variance share ≤ 0.5), fresh results file. No hypothesis evaluated before the amendment; all 25 runs fail the IOI competence gate.
- Exploratory observation, not a claim: unembedding row norms in pythia-14m-seed6 are ≈15× those of pythia-14m (median 5.82 vs 0.38).

## R17.2 — 2026-10-28 — Tier A (14M–410M, 50 runs × 2 tasks) analysed with the frozen script (round17_analyse.py → results/round17_summary.json)
Run under Amendment A on AMD RX 7700 XT / ROCm 7.2.1; 100 records, 0 pipeline failures; all configs report hidden/attention dropout 0, parallel residual, untied unembedding. 1B/1.4B (descriptive) and Tier B pending, so H17.4 is INSUFFICIENT for now.
- H17.1 REPLICATED. Joint top-3 heads chosen by our rule coincide with Within Noise's: 160M {8.10, 8.9, 8.2}, 410M {11.4, 18.8, 17.10}. comp_mean 160M 0.331 [0.294, 0.364], 410M 0.676 [0.655, 0.699]; LN share 0.001 and 0.002. Theirs: 0.269 / 0.411, LN share 0.15 / 0.03. Signs and the head sets agree; our magnitudes are larger and our 160M LN share is far smaller — definitions of DE and prompts differ; not reconciled.
- H17.2 (primary, 410M IOI, 9 gated runs; seed4 fails the competence gate at 0.62): PER-EXAMPLE COUNTERWEIGHT, as predicted. Median rho_blocks −0.45 (8/9 negative; seed3 +0.49), Wilcoxon one-sided p = 0.020; median c_dr_blocks −0.15. Secondary cells: 410M induction_w PER-EXAMPLE COUNTERWEIGHT (10/10 gated, median rho_blocks −0.73, p = 0.002); 160M induction_w PER-EXAMPLE COUNTERWEIGHT (6 gated, median −0.33, p = 0.016); 160M IOI INCONCLUSIVE (10 gated, median +0.06); 14M–70M INSUFFICIENT (IOI competence gate fails in all 30 runs; induction_w loses runs to the competence and tail gates).
- H17.3 SUPPORTED in both tasks: Spearman(log params, rho_blocks) induction_w −0.76 (n = 23, Holm p = 2e-4), IOI −0.62 (n = 19, Holm p = 0.004). For IOI the gated runs span only 160M and 410M, so this is in effect a two-size comparison. Emergence size (descriptive rule) 410M for both tasks.
- H17.5 NOT SUPPORTED: Spearman(log params, LN share) induction_w −0.30 (Holm p = 0.28), IOI +0.03 (p = 0.56). With a logit-difference readout the LN share is ≈ 0 at both 160M and 410M.
- Observations for interpretation (not tests): in IOI rho ≈ rho_blocks in every run (the LN term is negligible for a logit difference). In contrast to the 3-layer models of R14 (pure LN, blocks a mean shift), at 410M the block response co-varies per example with the direct effect. The tail gate removed 4/10 160M induction_w runs including the original (tail 0.98); a residual heavy tail exists in some 160M models even with word tokens — undiagnosed.
- Caveats: a per-example negative correlation can also arise from saturation of downstream nonlinearities rather than a learned opposing coupling; this round does not separate the two. Novelty NOT YET VERIFIED: Kanikona (Sep 2026) full text and forward citations of 2610.02173 must be read before any claim.

## R17.3 — 2026-10-28 — Tier A complete (incl. 1B, 1.4B) and Tier B complete; frozen analysis rerun (results/round17_summary.json)
212 run records, 0 pipeline failures (largest bookkeeping error 9% of its tolerance), all configs dropout 0. Two `missing` records (1.4B MemoryError, 160M step 2000 at power-off) were both rerun successfully afterwards. Logging defect, disclosed: the field `load_device_map` reads False in the 104 records written after `accelerate` was installed, although those loads did go through `device_map` (the field tested `hf_device_map`, which is unset for a single-device map); corrected in the script for future runs. Readouts are unaffected (bit-identical on a test model).
- H17.1, H17.2, H17.3, H17.5: unchanged from R17.2 (they use 14M–410M final checkpoints only).
- H17.4 (time; Tier B, checkpoints ≥ 512 passing the gates):
  - IOI: T-a SUPPORTED (6/6 trajectories: rho_blocks at step 143000 below the earliest gated checkpoint); T-b SUPPORTED (5/6 earliest gated rho_blocks > 0; exception 160M-seed2 at −0.20). 410M: earliest gated step 4000 with rho_blocks +0.59 to +0.79, final −0.59 to −0.76. 160M: earliest gated step 8000; finals +0.18, +0.27, −0.20 (falls, but two of three end positive).
  - induction_w: 5 evaluable (160M original's final fails the tail gate). T-a SUPPORTED (5/5); T-b NOT SUPPORTED (4/5; 160M-seed1 at step 2000 = −0.08).
  - Medians over 3 runs, IOI 410M by step: see paper/tables/tab_r17_time.tex. induction_w medians move from +0.22 (410M) / +0.06 (160M) at step 2000 to ≈ −0.84 / −0.42 at the end.
- Descriptive, single runs: 1B and 1.4B are strong per-example block counterweights in both tasks (IOI rho_blocks −0.82, −0.92; induction_w −0.74, −0.88). Joint top-3 IOI comp_mean 1B 0.15 [0.13, 0.18], 1.4B 0.50; Within Noise reported 1.4B 0.009 (CI includes 0) — disagreement, not reconciled (different head sets or DE definition likely).
- Reading (not a claim): in Pythia, block-level per-example opposition is absent or weak at ≤ 160M and appears from 410M upward; within 410M training it follows an early relay phase, in line with the R13 MLP dynamics and the Within Noise mean-compensation trajectory. Caveats from R17.2 stand (saturation vs learned coupling not separated; novelty unverified).

## R17.4 — 2026-10-28 — Originality gate on R17 (text extraction through a fetch tool, not a manual full read)
- Within Noise "Trophic Cascades" (Sep 2026): aggregates only (pooled means, bootstrap over prompts); no per-prompt covariance between direct effect and response; LN share only for final checkpoints; single runs. Its IOI head sets coincide with ours at 160M, 410M and 1.4B (1.4B: 10.7, 15.15, 13.1 — identical to our joint top-3). Yet comp 1.4B: theirs 0.009, ours 0.50 [0.47, 0.54]. Known differences: they mean-ablate over ABC (different-name) prompts and measure DE with the ablated run's LN scale; we use same-distribution means and frozen clean LN statistics. Not reconciled.
- Kanikona (8 Sep 2026): mechanism-level (antipodal GELU pairs) in Pythia-70M/160M + 15 PolyPythias at 160M; averages only; LN not separated; no size trend claimed; developmental ordering 8k→32k observational.
- NEW collision, read: Patrawala, Feng, Jones, Steinhardt, "LLM Layers Immediately Correct Each Other" (arXiv 2609.07876, 7 Sep 2026). Per-token cosine anti-alignment of adjacent layer contributions in a clean forward pass ("TLCM"); in Llama 3, OLMo, Mistral, Gemma, Qwen2; ABSENT in GPT-2 and Phi, which they relate to dropout blocks in those architectures (offered as possible, not proven); emerges during pretraining in OLMo (absent at ~5%, present by ~21% of training); linear α-intervention on layer inputs; not ablation-based, no LN/blocks split in the visible text, no Pythia, no size sweep. Relevance: per-token learned opposition that emerges during training is reported (different object: adjacent-layer contributions, not response to head ablation). Their dropout observation runs opposite in sign to our R12/R13 small-model rule and must be confronted in the paper.
- NEW collision, read: Rohweder, Dutta, Gurevych, "Hierarchical Latent Structures in Data Generation Process Unify Mechanistic Phenomena across Scale" (arXiv 2603.06592 v2, Jul 2026). Theory: Hydra effect from hierarchical latent data + decorrelated gradients + directional concavity of the readout (a second-order mechanism); toy models and OLMo-1B checkpoints; Hydra rises during training; no size sweep, no per-example analysis, LN not separated, dropout not discussed.
- Tigges et al. 2024 (2407.10827): self-repair only mentioned as a hypothesis for circuit stability across Pythia training; not measured.
- Verdict: the R17 measurement (per-example covariance of head-ablation response with an exact LN/blocks split, seed-replicated across five Pythia sizes and across training) was not found in the works read. Status remains NOVELTY NOT YET VERIFIED (no exhaustive citation search of 2610.02173 / 2609.07876 yet). The concavity account makes R17's main caveat concrete and testable → R18.

## R18 — 2026-10-28 — Protocol frozen (R18_protocol.md): first-order vs higher-order counterweight by dose. Not yet run.
Key methodological point established before running (order gate, synthetic): rho = corr(d, r) is invariant to dose for a homogeneous response of any order, so it cannot separate a learned linear coupling from saturation/concavity; the centred slope b(α) and Λ = b(0.03)/b(1) can. Predictions: 410M both tasks FIRST-ORDER COUNTERWEIGHT and LINEAR (affine dose law), against HIGHER-ORDER DOMINATED (concavity account).

## R17.5 — 2026-11-25 — New collision (flagged by an external model, verified and read via fetch extraction): arXiv 2611.07891
Gupta, Kukreja, Kumar, Mittal, Dabas, Sah, Cambria, Shah, Wang, Anand, "When Bigger Becomes Brittle: Why Compression Hurts More as Language Models Scale" (v1, 5–6 Nov 2026).
- IOI, zero-ablation of the top-k retrieval heads (multi-head sweeps), logit difference; identity H = D − R − B − N (deficit, copy-suppression release, net backup response, final normalization), DE with clean final-norm scale; per-prompt quantities reported as means (no per-prompt covariance found). Pythia 410M, 1B, 1.4B, 2.8B, 6.9B, 12B final checkpoints, OPT 125M–6.7B, GPT-2 XL, Llama 3.1 8B; intermediate checkpoints for standing suppression only; no seeds beyond pruning masks; no dropout discussion; no linearity/saturation test.
- Findings: at a matched deficit, 410M–1.4B restore most of the loss (output harm H = −0.07, −0.23, −0.03), 2.8B–12B retain most of it (H = 0.48, 0.56, 0.58); the attention response offsets ≈80% of the post-release remainder at 410M vs ≈9% at 12B. Final-normalization share small and non-monotone.
- Consequence for us: our "counterweight strengthens with size" is established only for 14M–1.4B and must be stated with that bound; their decline begins at 2.8B, outside our range, so there is no direct contradiction. Open and testable: does the per-example block counterweight also weaken at 2.8B–12B, or do mean repair and per-example opposition dissociate? Requires ≥ 40 GB (6.9B) / 80 GB (12B) GPU in fp32.
- External suggestion recorded for a future protocol (not applied to the frozen, half-run R18): signed dose sweep (±α) — odd part (r(α) − r(−α))/2 vs even part (r(α) + r(−α))/2 isolates even-order (saturation/concavity) terms directly; exact JVP as a check on the small-α finite difference.


## R17.6 — 2026-11-25 — Audit of the external review (Reviewer B, REVIEW_B_R19.md) — claims checked by fetch before acting
- VERIFIED (arXiv 2610.02173 v1, main text read): signed dose ladder λ ∈ {+1, +½, 0, −½, −1, −3, −5, −7}; "a quadratic term changes γr by less than its standard error (App. K)"; linearity certified on |λ| ≤ 1, saturation beyond; terms defined: counterweight γr < 0, relay γr > 0 (across doses, per direction); weight-alignment statistic "ordinal and unsigned"; models Llama-3-8B, Gemma-2-9B, Qwen2.5-7B, Mistral-7B (instruct; base in App. H) and GPT-2 Small IOI. No per-example correlation across prompts, no size sweep, no training trajectory, no dropout, no Pythia found in the read text.
- NOT VERIFIED: the L11.h10 / L10.h7 curvature example (appendices read only through a summary); "Path-Space" (OpenReview yerFqgICph) — page behind a browser check, not found by web search; not to be cited until read.
- VERIFIED (arithmetic): Drop Dropout's ≈1.1B training tokens = 1.1e9 / (1024 × 2048) ≈ step 525 of EleutherAI Pythia; our 410M is still a relay at step 4000 (8.4B tokens). With R17's absence of block counterweights at 160M even at 300B tokens, a 160M/1.1B-token retrain (D1 fallback) is predicted to be uninformative. D1 as written is dropped.
- VERIFIED (arXiv 2609.05275 + HF repos read): Elhoushi et al., "Don't Drop Dropout" (Cerebras/MBZUAI, 4 Sep 2026), matched baseline vs sub-layer vs whole-layer dropout at 20 tokens/parameter. Public repos under huggingface.co/melhoushi include a matched pair with identical config.json: common_pile_h640_d13_gbs48_tpp20.0_lp0.0_null and common_pile_h640_d13_gbs48_tpp20.0_lp0.4_linear_linear_reverse (≈271M, 13 layers × 10 heads, ALiBi, relu², LayerNorm, ≈5.4B tokens; custom code "celerity", trust_remote_code, pickle .bin, no model card). UNKNOWN: seed and data order shared across arms; meaning of "linear_linear_reverse"; residual layout (parallel vs sequential).
- Consequence: the review's ranking is partly accepted (D1 dropped; D3 demoted to a supporting check because the dose-linearity question is owned by 2610.02173; terminology to be credited), partly replaced (a $0 matched structured-dropout test on public checkpoints instead of training A1). See STRATEGY_R19.md §7.

## R17.7 — 2026-12-13 — Status check and scoop check after an 18-day pause
- Status (from results/round18_dose.jsonl, unchanged since 2026-10-28): R18 Tier A has 18 model checkpoints (36 run records): 160M original + seed1–9, 410M seed1–8. Missing: 410M original (paging-file error 1455), 410M-seed9, 1B, 1.4B; Tier B not started. One pipeline failure (160M-seed9 induction_w, G2). Not analysed (no interim look). The Reviewer B follow-up (FOLLOWUP_B_R19.md) has no recorded answer. R19 (melhoushi) not started.
- Scoop check (web search, 2026-12-13; queries on per-example self-repair correlation, dropout × self-repair, counterweight/relay, follow-ups of 2610.02173 / 2611.07891 / 2609.07876): no work found that measures the per-example correlation between a head's direct effect and the downstream block response, its emergence with size or training, or its dependence on dropout. Newly read:
  - Yao, Boguraev, Pimentel, Mahowald, "The Emergence and Sparsification of a Syntactic Circuit" (arXiv 2610.33299): Pythia-1B and ten Pythia-410M seeds over training checkpoints, subject–verb agreement circuits, mean-ablation necessity/sufficiency, head handoff over training. No self-repair, no per-example covariance, no LN split, no dropout. Overlap: same models and seeds, different question. Cite.
  - Haj Ahmed, Bandarkar, "Do Mixture-of-Experts Transformers Repair Routing Errors?" (arXiv 2612.12529, 8 Dec 2026; abstract read): apparent self-repair after misrouting is no larger than the shrinkage of same-size random noise; normalization and the shared expert reduce damage. Consequence for us: R17 has no matched random-perturbation control. A negative rho_blocks could in principle reflect generic contraction of any perturbation rather than a response specific to the head's computation. This control must be added before any claim (R18c).

## R18.1 — 2026-12-13 — R18 Tier A + B complete; frozen analysis (round18_analyse.py → results/round18_summary.json, paper/tables/tab_r18_dose.tex)
74 run records (37 checkpoints × 2 tasks), all present; the two `missing` records in the file (410M original step 143000, 2026-10-28; 410M-seed2 step 32000, 2026-12-13) were both rerun and passed. One pipeline failure: 160M-seed9 induction_w (G2). G0 passed in all 21 process invocations; G4 reproduced R17 in all 74 records (max diff 2.7e-4, heads identical). Deviations in R18_protocol.md §8.
- H18.1 (primary): FIRST-ORDER COUNTERWEIGHT in both cells, as predicted. 410M induction_w: 10 gated runs, median rho_blocks(0.03) −0.81, b_blocks(0.03) < 0 in 10/10, Wilcoxon p = 0.001 (Holm 0.002). 410M ioi: 9 gated (seed4 competence), median rho_blocks(0.03) −0.55, b_blocks(0.03) < 0 in 8/9, p = 0.006 (Holm 0.006).
- H18.2 (primary): LINEAR in both cells, as predicted; the concavity account's HIGHER-ORDER DOMINATED is not seen. Median Λ induction_w 1.25, bootstrap 95% CI [1.16, 1.80] (n = 9 with b_blocks(1) < 0); ioi 0.92 [0.61, 1.12] (n = 8). Observation, not a test: in induction_w the CI excludes 1 (Λ > 1 in all 9 runs), i.e. the full-dose slope is smaller in magnitude than the small-dose slope; the higher-order part works against the counterweight at α = 1, it does not create it.
- Secondary: 160M ioi NOT SHOWN (as predicted; 4/10 runs b_blocks(0.03) < 0); 160M induction_w INSUFFICIENT (5 gated < 6; descriptive median Λ 1.49). 1B, 1.4B single runs: Λ 0.93–1.31. LN slope b_LN(0.03) small (median −0.09 induction_w, −0.007 ioi at 410M).
- Tier B (exploratory, 410M × 3 runs): at step 4000 IOI b_blocks(0.03) > 0 in 3/3 (+0.07…+0.15; rho_blocks(0.03) +0.55…+0.80): the early relay is also present at small dose. Induction_w Λ 1.79–2.49 at step 4000, 1.13–1.41 from step 16000 on.
- Limits: Λ is a finite difference (α = 0.03), not an exact JVP; no random-perturbation control yet (R18c), so a first-order negative coupling could still be generic contraction rather than specific to the head. Dose linearity per direction is published (2610.02173); what R18 adds is that the per-example (cross-example) block opposition in Pythia-410M is already first order. Novelty NOT YET VERIFIED.

## R18c + R19 — 2026-12-13 — Protocols frozen (R18c_protocol.md, R19_protocol.md). NO REAL RUN YET.
- Decision (Mohamed, 2026-12-13): R18c (head-specificity control: rotation/Gaussian perturbations of matched write norm or matched damage) runs first; R19 is a controlled continued-training test on pythia-160m-seed1…9 with four paired arms (no noise; DropHead 0.1; DropHead 0.3; same-energy random-direction noise at the attention output). melhoushi pair moves to R20 (external check); GPT-2 vs Pythia stays exploratory.
- Code: round18c_specific.py, round18c_analyse.py, round19_drophead.py, round19_analyse.py. Selftests passed on tiny random GPT-NeoX models and synthetic records only (numbers in the protocols §3). R18c reproduces R18 measure_dose on tiny models to ≤ 8.4e-7.
- R19 token budget is set by a pilot on pythia-160m (original) that computes no rho (manipulation and competence only); the chosen budget goes into R19_protocol.md §9 before any confirmatory run.

## R20-theory — 2026-12-14 — Exploratory theory session (THEORY_R20.md, theory/ scripts). Not confirmatory; novelty NOT YET VERIFIED.
- Exact gradient-flow identity: a downstream path's coupling equals the conductance-share-weighted integral of the required changes in the head's total sensitivity (numerical check 1.6e-6). A relay → counterweight flip requires (i) an early rise, (ii) a later context-specific required decrease (redundant paths arriving, or noise on h), (iii) a shared ("pinned") direct path and a context-specific downstream path whose conductance does not vanish at zero. Toy models: flips in 6/6 seeds when ≥ 2 redundant paths arrive in one context; none under uniform decreases, balanced small-init factorisation, or downstream-dominated conductance (all reported).
- Post hoc on R17: the induction_w flip at 410M coincides with the rise of the effective number of direct-effect heads in 3/3 runs; pooled Tier-B association between N_eff and rho_blocks is −0.61 (IOI) / −0.47 (induction_w), but only −0.36 / −0.35 after controlling for step and run (n.s.); IOI seed1 runs against it; no cross-seed relation for induction_w at 410M. Weak, confounded evidence.
- Proposed R20 (to be frozen before any run): per-example test P1 (opposition stronger where other heads already carry the answer, controlling for clean margin and LN scale), per-head P2, cross-task P3, time P4; kill criteria in THEORY_R20.md §5.

## R20-review — 2026-12-14 — Audit of the external review of THEORY_R20 (Reviewer B, REVIEW_B_R20.md); claims checked by fetch before acting
- ACCEPTED (logic checked): the single-context share identity fails once the direct write is shared across contexts; Adam/weight decay/LN break it further. THEORY_R20 §1 corrected (§7 added); simulations unaffected (they integrate the coupled dynamics).
- VERIFIED and new: arXiv 2610.04119 (Dahiya & Blondin, 2 Oct 2026). Pythia 160M/410M/1B IOI: copying first, a suppressing head later; the mature head's parameters close 35.3/67.9/40.5% of the floor-to-mature logit-difference gap. A non-redundancy account of the IOI flip; does not address induction or why the suppressor forms.
- VERIFIED: LessWrong, Han Xiao, "Do tabular foundation models repair themselves?" (26 Aug 2026). Many redundant (dataset, layer) points, weak self-repair → redundancy alone is not sufficient.
- PARTLY WRONG in the review: arXiv 2606.24964 (Ferreira da Silva & Heimersheim) reports p > 2 plateaus for feature directions vs p ≈ 2 for random (consistent), but the abstract says robustness is LOWER along pure feature directions; the review's reading as stronger correction is not supported. arXiv 2609.39259: the "≈0 correlation / 0.2386" numbers are not in the abstract → UNVERIFIED.
- NOT VERIFIED: Section E's claims of exact Adam-state and data-order replay from public Pythia checkpoints, and the 38–39 GPU-h estimate. Even if right, ≈ USD 85 on an A100 is above the USD 35 cap.
- ADOPTED for the R20 protocol (to be frozen): (1) intermediate pre-LN statistics frozen pass ("int-LN-frozen"); (2) downstream attention-weights frozen pass ("QK-frozen"); (3) dependent variable = head-specific excess r_blocks(head) − r_blocks(rot_n) at α = 0.03, analysed by interaction regression, never by the ratio r/d; (4) margin covariate excludes the head's own contribution; (5) redundancy measured by upstream write-direction overlap R_proj and by small-dose co-ablation interaction, not by summed direct effects; (6) P2 over all heads above an energy floor, controlling for layer; (7) IOI suppressor onset (2610.04119) recorded as a competing covariate.

## R18c.1 — 2026-12-14 — R18c Tier A (160M, 410M) analysed with the frozen script; 1B, 1.4B and Tier B missing (disk full)
- Run on RX 7700 XT. 20 checkpoints measured; 8 jobs `missing` with OSError 28 (no space left on D: the run was started without --purge-cache, so the HF cache filled the disk). One pipeline failure: 160M-seed9 induction_w (as in R18). G4 reproduction of R18: 40 records, max diff 0.0, heads identical → PASS.
- H18c.1 (primary, control rot_n, Holm over two cells):
  - 410M induction_w: SPECIFIC. n = 10, median S = −0.33, bootstrap 95% CI [−0.37, −0.30], Holm p = 0.0039; rho_blocks(mean) −0.73 vs rot_n −0.39. Secondary controls all SPECIFIC (gauss_n −0.33, rot_d −0.43, gauss_d −0.44; p = 0.002 each).
  - 410M ioi: INCONCLUSIVE. n = 9, median S = −0.13, CI [−0.30, +0.01], Holm p = 0.082; rho_blocks(mean) −0.45 vs rot_n −0.29. Secondary controls inconclusive (gauss_n S = +0.01).
  - Prediction was SPECIFIC in both cells: met for induction_w, not shown for IOI.
- Secondary: 160M induction_w INSUFFICIENT (5 gated; S ≈ −0.12 to −0.15 descriptive); 160M ioi INCONCLUSIVE with S > 0 for all controls (+0.10 to +0.27): at 160M the head's own perturbation is opposed less than random ones.
- Reading (not a claim): in induction at 410M, about half of the opposition is generic (random perturbations of the same write norm are opposed, rho ≈ −0.39) and half is specific to the head (S ≈ −0.33). In IOI the opposition is mostly generic at this sample size. This fits a token-generic suppression account of IOI (2610.04119) better than a head-specific one; it is not tested here.
- Pending (execution only, no change to the protocol): rerun the 8 missing jobs with --purge-cache after freeing disk space; the analysis will be rerun unchanged and both outputs reported.

## R21-draft — 2026-12-14 — Redundancy test drafted (R21_protocol.md: DRAFT, not frozen, not run)
- Numbering: R20 is the melhoushi external check (decision of 2026-12-13, §R18c + R19), so the redundancy test is R21. `round20_redundancy.py` is the superseded draft; `round21_redundancy.py` is the same code plus two per-head fields (mean_d1, a suppressor proxy; median |INT|) and R21 file names.
- Selftest fix, with a correction to HANDOFF_R20: the QK attention-check failure was not caused by sdpa. The clean reference pass ran with the probe state unset, and the hooks inherited from round18c_specific.py dereference the state. Fixed inside round21_redundancy.py with a neutral state; round18c_specific.py is untouched. SELFTEST PASS (cloud, tiny random GPT-NeoX, both residual layouts, torch 2.15.0, transformers 5.27.1): QK-frozen downstream attention diff 0.0, layer 0 diff 0.0, unfrozen diff 0.52–0.79; other gates as before. GPT-NeoX qkv layout [q|k|v] per head confirmed in the 5.27.1 source. `round21_analyse.py --selftest` PASS on synthetic records.
- Added to the design: reproduction gate against R18 rho_blocks at α = 0.03 for shared heads (1e-3), INT measurability gate (≥ 10× bookkeeping error), separation of resolved and unresolved `missing` records in the analysis. Open choices in R21_protocol.md §8, including a newly flagged one: R_proj divides by the head's own write norm per example, so z-scored R_proj can be dominated by a few examples (rank transform proposed). Sent for external review (BRIEF_B_R21.md). Freeze only after the author's approval.
- R18c rerun status at 11:44: 1B done; 1.4B running (job 22/28, started 11:22:48); the job started at 02:15:44 wrote no record (R18c_protocol.md §8).

## R21-review — 2026-12-14 — Audit of the external review of the R21 draft (Reviewer B, REVIEW_B_R21.md). Estimator claims checked by our own simulation (audit_r21_sim.py: R21's own interaction(), K = 3 rot_n, n = 600, 100 trials per cell, head write aligned with the readout), sources by fetch
- REJECTED as stated (headline; flaws 1A, 1B): "γ_spec ≤ −0.05 in 79–99% of null runs" for R21's R_proj. R21 centres both the head's write and the peers' writes on the mean-ablation mean. With the exact centred estimator the false-positive share is 0.00 under independent, co-firing and constant peers (z-scored and rank-normal). The mechanism reproduces only if R uses the raw, uncentred head activation: 0.19 (z) and 0.26 (rank), median γ_spec −0.03.
- CONFIRMED in direction (1E, validity and power): centred R_proj measures co-fluctuation of the peers with the head, not how much the peers carry the answer. With a planted dependence of the opposition on peer support, γ_head is +0.001 with R_proj and −0.26 with the static readout-aligned overlap R_OV (peers' centred writes projected on P_{W_O,h} w_U,i, normalised; the head's own activation does not enter). ADOPTED: R_OV (rank-normal) as the primary covariate; R_proj kept as secondary.
- Observation from the same simulation (ours, not in the review): when the support-dependent opposition acts on a residual direction that rot_n draws also write into, γ_rot absorbs it (−0.28) and γ_spec ≈ 0. γ_spec detects only head-specific modulation; a readout-channel modulation appears in γ_head and γ_rot alike. Both are reported.
- ACCEPTED (logic): δ was motivated by rho, while γ scales with sd(r)/sd(d) (R21 §8.1 already flagged the unmeasured scale). Open decision: the review's γ_rel = γ_spec / max(|b_head|, 0.05) with δ_rel = 0.10, or standardising r and d within each perturbation before the regression (dimensionless γ, no floor).
- ACCEPTED, to implement before freezing:
  - allLN-frozen variant (intermediate and final LN statistics clamped; no extra pass);
  - INT at α_INT = 0.25 (α² gain 69.4×, arithmetic checked; 3 extra passes per head);
  - orth_w control: same per-example readout component and norm, direction outside the readout and W_O,h, injected in the residual stream. It costs one pass per variant measured, not one in total as the review says;
  - IOI supp-frozen descriptive pass: downstream heads with positive mean direct effect, chosen on a held-out split, clamped to clean.
- ACCEPTED (self-correction): the mean_d1 subset on the target head does not address 2610.04119, because the suppressor sits downstream. It is demoted to descriptive.
- PARTLY ACCEPTED: the intermediate logit-lens margin M_{l_h} as a sensitivity covariate only (intermediate logit-lens readouts in Pythia are noisy, and a noisy proxy does not remove errors-in-variables); prompt-level averaging for induction as a sensitivity check.
- Causal step:
  - (a) Graded subspace-surgical knockout of upstream partners, with matched low-overlap or orthogonal-subspace controls: accepted as the next design after R21. It separates online from weight-baked compensation; it does not test training-time causation.
  - (b) Unconditional head duplication cannot test the account. ACCEPTED: our own toy result is that context-uniform redundancy gives no flip.
  - The 3-arm context-gated design (T: repeated-token gate; C1: uniform gate; C2: gated orthogonal write) is recorded as a candidate, not adopted. UNVERIFIED in it: the share of repeated tokens (35–45%), throughput and rental prices (blog source not opened), and branching at step 30000. The Pythia abstract supports reconstructing the exact data order and says nothing about optimizer states, so Adam would restart.
  - WRONG number: the page cited for Pythia-160M training cost (2601.21698) states ≈ 1,140 A100 GPU-hours for its 160M runs; 1,030 is not there.
- Literature (abstracts read by fetch):
  - 2609.39259 (Chen et al., 30 Sep 2026): input-conditioned functional substitutability. The abstract mentions no heads, ablation or self-repair. The full text must be read and cited before any novelty statement.
  - 2402.15390 (Rushing & Nanda 2024): self-repair varies significantly across prompts (final-LN scale, Anti-Erasure neurons). Prompt-level variation is known; R21's question is its dependence on peer overlap.
  - 2606.06267, 2610.34144 and 2602.01442 exist as described; the apparent title mismatches in the review's query list are subtitles of the same papers.
  - The review's verdict that the exact per-example question was "not found" is recorded as its search report. Status remains NOVELTY NOT YET VERIFIED.

## R18c.2 — 2026-12-14 — R18c complete (28/28 jobs); frozen analysis rerun unchanged (round18c_analyse.py, SHA-256 24af592a…; output results/round18c_summary_rerun.json; the first output round18c_summary.json is kept)
- Execution: the rerun of the 8 missing jobs finished on the RX 7700 XT (--isolate --purge-cache). The job started at 02:15:44 had written no record; it was rerun from 11:22:48 (R18c_protocol.md §8). The analysis was run in a cloud CPU machine on the staged results file with the unchanged script (selftest PASS).
- G4 reproduction of R18: 56 records, max diff 0.0, heads identical → PASS. The script reports "missing: 8": all eight are the disk-full records of the first execution, and all were later completed.
- Primary and secondary verdicts are identical to R18c.1 (same Tier A data): 410M induction_w SPECIFIC (S −0.33, Holm p = 0.0039); 410M ioi INCONCLUSIVE (S −0.13, p = 0.082).
- Descriptive (single runs, not tested). S is the specificity vs rot_n; the rho values are rho_blocks(mean, α = 1).
  - 1B: induction_w rho −0.74, S −0.56; ioi rho −0.82, S −0.37.
  - 1.4B: induction_w rho −0.88, S −0.42; ioi rho −0.92, S −0.34.
- Tier B (exploratory; 410M original, seed1, seed2):
  - IOI: at step 4000 the head-specific part is a relay in 3/3 runs (S +0.44, +0.47, +0.46; rho +0.79, +0.70, +0.59). At step 16000 S is +0.21, +0.07, −0.22. At step 143000 it is −0.30, −0.25, −0.34. The head-specific coupling itself changes sign during training in 3/3 runs.
  - induction_w: S is negative already at step 4000 (−0.21, −0.11, −0.07) and grows to −0.33, −0.33, −0.39 at the end.
  - Reading (not a claim, n = 3): R18c's stated basis for predicting SPECIFIC (a purely generic contraction would not change sign with training) is consistent with the IOI trajectory of the specific part.

## R21-review-2 — 2026-12-14 — Audit of the second external review of the R21 design (Reviewer A, REVIEW_A_R21.md; brief BRIEF_A_R21.md). Its code (review_a_r21_sim.py) was rerun unchanged in the cloud; key sources opened by fetch
- REPRODUCED exactly: all 136 rows of both Task A tables (standardised and raw), the power table, the aggregation table, the repeated-token arithmetic and the cost arithmetic.
- CORRECTION to R21-review (ours): our "false-positive share 0.00 for centred R_proj" holds only for sign-symmetric head activations. Centring does not impose symmetry. With a skewed (centred, variance-matched lognormal) head mode and a constant offset between test-time peers and the reference mean, centred R_proj crosses −0.05 in 1.000 of trials (Reviewer A "skew"). The review's 79–99% claim remains unsupported as stated, but neither side has a general result. R_proj is demoted to descriptive.
- ACCEPTED (computed by Reviewer A, reproduced by us):
  - Standardising r and d within each perturbation manufactures specificity when response noise per unit direct effect differs between head and controls ("noisy": O specificity −0.146, crossing share 0.983). Our recommendation of standardised γ is WITHDRAWN. The primary goes in common raw units (one head scale), with s_d and s_r reported.
  - A live final LN leaves a radial term on the block update that the base subtraction does not remove ("radial": O specificity −0.052, share 0.517; with frozen final statistics −0.001). Primary readout: final-LN statistics frozen.
  - Shared input plus the head's own saturation fools R_OV and both controls ("satCo": specificity −0.118, share 0.838; orth contrast 1.000; the oracle adjustment removes it). Required: cross-fitted residualisation of outcome and interaction on the head's own state, plus peer shuffles within state bins. If the effect disappears, report it as unidentified.
  - A modulation shared with the readout channel is invisible to both specificity contrasts ("read"): γ_head is reported as well.
- ACCEPTED (logic; checked):
  - H21.3 is degenerate. With a within-head rank-normal transform, every head's mean R_OV is exactly 0 (rerun prints 0.0), so P2 ranks a constant. H21.3 is removed from the kill rule; P2 needs untransformed R_OV in common units on a separate split.
  - orth_w redesigned inside the write subspace: a·u + sqrt(‖X‖² − a²)·q, with u = P_S w/‖P_S w‖ and q ∈ S ∩ u⊥, realised through W⁺ at the head.
  - Prompt weighting: one index per prompt, or inverse-count weights, with prompt-cluster resampling.
  - Head discovery on a split disjoint from evaluation.
  - A direct peer-injection test (donor residual along the support channel, high vs low, about 6 sweeps) as a cheap check of contemporaneous sensitivity.
- VERIFIED by fetch:
  - The native PolyPythias checkpoints carry ZeRO optimizer states per branch: the card of EleutherAI/neox-ckpt-pythia-160m-seed1 lists zero_pp_rank_*_optim_states.pt and 154 step branches. This corrects our brief's premise and the R20-review "not verified" entry on optimizer states. Restorability and the cards of the other seeds are not checked.
  - Pythia-160M config (EleutherAI/pythia models/160M/pythia-160m.yml): Adam (0.9, 0.95), lr 6e-4 → 6e-5 cosine over 143000 iterations, weight decay 0.1, sequence length 2048, dropout 0. Observation for R19 (frozen, not run): its continued-training regime (AdamW, wd 0.01, constant LR 1e-4, 1024-token sequences) differs from Pythia's own. That is a design choice of the protocol, not a deviation; it must be stated when R19 is interpreted.
  - arXiv 2503.01896 exists (Chhabra, Zhu, Khalili, 27 Feb 2025: toxic fine-tuning, localised corruption, "neuroplasticity" on retraining). Its abstract does not mention self-repair; the review's appendix-level claim is not checked.
- NOT CHECKED by us: the review's full-text reading of 2609.39259 (its boundary — CFS measures recovery by an extra scaling intervention, not the native signed response — is consistent with the abstract); the GPU rental price; the repeated-token rate on the actual Pythia training stream (62.56% is from a 100-window derivative sample).
- Causal design: the review argues the 3-arm gated-duplicate design does not manipulate pinning (a suffix can divide the gate out). It proposes a 2 × 4 factorial: shared vs released context gains × aligned, orthogonal, uniform and sham writes. The prefix through the selected block is frozen, 96 steps, an exact sign test over 9 seeds. Recorded as candidate R22, not adopted. Throughput is unmeasured; the review's own estimates are USD 10–31 on one A100 or 26–100 h locally.

## PAPER-gate — 2026-12-14 — Originality gate before the preprint (Reviewer A, ORIGINALITY_A_R21.md) and scoop sweep Oct–Dec 2026 (Reviewer B, SCOOP_B_DEC2026.md); decisive claims checked by fetch
- Verdict of the gate: all six Pythia claims are PARTIAL; none is PRIOR as stated, and none may carry a priority claim.
  - C1 (size), C2 (training reversal), C3 (order), C4 (specificity), C5 (specificity over training), C6 (LN share).
  - Recorded as the review's judgment; status remains NOVELTY NOT YET VERIFIED.
- VERIFIED by fetch:
  - McGrath et al. 2023 (arXiv 2307.15771), Fig. 7: across 1,209 Counterfact contexts in Chinchilla-7B, the compensatory effect is regressed on the direct effect per attention layer. At layer 23 compensation explains 92% of the variance; the slope is below one past layer 13. Cross-context regression of compensation on direct effect is therefore prior work at the layer level; ours is per head, with an exact final-LN split, across sizes, seeds, checkpoints, doses and random controls.
  - Within Noise post (24 Sep 2026, modified 6 Nov 2026): Pythia-410M IOI mean compensation c = 1 − TE/DE is −0.870 / −0.417 / +0.057 / +0.411 at steps 4000 / 8000 / 16000 / 143000. Its final-LN share is 0.15 at 160M and 0.03 at 410M. The aggregate training reversal is prior; our C2 is its per-example, per-head extension.
  - New related works (abstracts):
    - arXiv 2610.01165 (Tao, Cheng, Xie, 1 Oct 2026): single-block bypass responses across pretraining trajectories incl. replicated Pythia runs; pooled matched downstream response falls while local missing-update magnitude rises.
    - arXiv 2611.27911 (Kim, Lim, 23 Nov 2026): norm-matched random-direction baselines for cross-layer components in Pythia/OLMo/Amber checkpoints.
    - arXiv 2606.07560 (Wang; v5 4 Oct 2026): writer vs canceller function-vector heads in three Pythia models.
    - arXiv 2611.07478 (Agarwal et al., 6 Nov 2026): a downstream rescue layer opposing a sign stamp, with matched random-direction controls, in 14B–675B models.
  - Author names of arXiv 2610.04119: Tejas Dahiya and Cole Blondin.
- ACCEPTED (logic checked):
  - A difference of correlations is not an additive share, so "about half of the opposition is specific" is withdrawn.
  - Separate significance in two tasks does not establish a task difference, so no task-difference claim is made.
  - A sign change of S can come from either arm, so the control's ρ is now shown beside the head's.
  - The LN-share statement is limited to our per-example definition, with the Within Noise estimator cited.
- C3 counterexample (Reviewer A): a response can vanish to first order yet give equal slopes at two doses. It is correct for two doses. Post hoc check on the existing R18 file (all 10 runs at 410M, median over runs of the per-run median block slope):
  - induction −0.46 / −0.46 / −0.43 / −0.32 at α = 0.03 / 0.1 / 0.3 / 1;
  - IOI −0.12 / −0.12 / −0.12 / −0.11.
  The constructed counterexample would give about 0.31 of the endpoint slope at α = 0.1, so it is excluded in this range. The paper states this as a description of the measured doses, not as a test.
- NOT CHECKED by us: the review's section-level readings of the other works (Rushing & Nanda Fig. 3, Gupta et al. Table 3a, Dahiya & Blondin controls, Gong et al. dose steps); the Kanikona article (404 for the reviewer too; excluded).
- Paper revised accordingly (main.tex, sections/pythia.tex, references.bib, tables/tab_r18c_time.tex now shows the control ρ). The title is unchanged pending the author's decision. The review proposes "How downstream blocks respond to attention-head perturbations across Pythia training and scale".

## R19.0 — 2026-12-14 — R19 selftest and benchmark on the author's machine (execution only; no ρ computed, no data prepared)
- `round19_drophead.py --selftest`: PASS. p = 0 noise is the identity (0.0); randdir norm match 7.5e-8; drop rate 0.2998; resume after a simulated crash is bitwise identical (0.0); micro-batch 8 vs 2 differs by 1.1e-5; heads are fixed across arms; pipeline gates pass.
- `--bench --micro 4` (pythia-160m original, random token ids, so the reported losses of about 23–26 nats are not language-model losses):
  - fp32: 681 tok/s, peak 8.8 GB.
  - bf16: 1572 tok/s, peak 8.2 GB. The fp32 vs bf16 loss differs by 0.53 nats on random tokens.
  - Training attention ran through sdpa, with ROCm warnings that flash and mem-efficient attention are experimental on this GPU.
- Consequence: the protocol's planning estimate (≈ 10k tok/s, ±50%) was about 6× too optimistic. In bf16 the pilot needs about 35 h, and the confirmatory runs need about 159 h at 25M tokens (318 h at 50M, 636 h at 100M), plus measurement.
- Open before any run (to be recorded in R19_protocol.md §9 if adopted):
  - R19 §2 makes bf16 conditional on `--bench` passing, but the script defines no numerical pass rule. A bf16 vs fp32 loss check on real held-out text (after `--prepare-data`) is the natural criterion.
  - Execution venue (local or rented) is open. Rental is allowed only after a cloud selftest and a ~1 h pilot whose gates pass, within the USD 35 cap.

## R19.0b — 2026-12-14 — Second benchmark with AOTriton attention; bf16 rule fixed (execution only; no ρ computed, no data prepared)
- `--bench --micro 4` with `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` (random token ids):
  - fp32: 1626 tok/s, peak 6.54 GB.
  - bf16: 10,255 tok/s, peak 5.82 GB. The fp32 vs bf16 loss differs by 0.398 nats on random tokens.
- Consequence: pilot ≈ 5.4 h; confirmatory ≈ 24.4 / 48.8 / 97.5 h at 25M / 50M / 100M tokens, plus measurement. R19 can run locally at USD 0. The earlier R19.0 hours are superseded.
- The AOTriton kernel is labelled experimental, and random-token losses say nothing about correctness. A numerical rule was therefore fixed in R19_protocol.md §9 before any real-text loss was seen:
  - `round19_precision_check.py` runs on the first 16 held-out sequences, with pythia-160m (original).
  - sdpa vs eager in fp32: |Δloss| ≤ 1e-3 nats and relative gradient difference ≤ 1e-2.
  - sdpa bf16 vs eager fp32: |Δloss| ≤ 0.02 nats.
  - On failure: `--train-attn eager` (sdpa check), or `--amp fp32` (bf16 check only).
- `round19_precision_check.py --selftest` (tiny random model, CPU): PASS. sdpa vs eager loss difference 0.0, gradient difference 3.8e-7.

## PAPER-gate-2 — 2026-12-14 — Reviewer A originality gate, part 2 (small-model claims S1–S7 and title)
- Input: `ORIGINALITY_A_2.md` (Reviewer A, 14 Dec 2026). Verdict: S1–S7 all PARTIAL; none PRIOR, none NOT FOUND. Current title rejected ("decides" asserts sufficiency). Reviewer A proposes: "Relay or Counterweight? Downstream Responses to Hidden-Unit and Attention-Head Ablation".
- VERIFIED by us (source opened):
  - Within Noise §9–10: standard dropout 0.1 on embeddings, attention weights and residual branches; DropHead 0.1 per sequence, no other dropout; 6 seeds per arm; 0.359 / 0.615 / 0.670; final normalisation counted as repair.
    - Correction to Reviewer A: at matched validation loss the post reports each dropout arm against no dropout (+0.251, +0.309), not DropHead against standard.
  - Chhabra, Zhu & Khalili (NAACL Findings 2025) App. D: the hypothesis is dropout and circuit amplification (Reviewer A quoted only the first half). Fig. 13 values stay positive, read from the axis range.
  - Wang et al. 2211.00593 §3.4: dropout stated as a hypothesis for backup heads.
  - Srivastava et al. 2014 §10, Table 10: Gaussian noise matched in mean and variance to Bernoulli dropout (MNIST, CIFAR-10).
  - Exist as described (abstract or first pages):
    - Zhou et al. 2004.13342 (DropHead drops entire heads);
    - Poole et al. 1406.1831;
    - Judd & Munro, NIPS 1992;
    - Murray & Edwards, NIPS 1992;
    - Gupta et al. 2009, J. Hydrol. 377:80–91;
    - Vincent et al., ICML 2008;
    - Barrett, Denève & Machens, eLife 2016 ("redundancy alone is not sufficient for compensation");
    - Shaikh et al. 2603.13314;
    - Shah, Olivier & Raj 2005.14070;
    - Huang 2610.00373;
    - Ahmad, Seth & Sankarapu 2610.02173 (author names corrected in the bib).
- Algebra and statistics re-derived by us:
  - κ = 1 − (1+c)² for r = cd;
  - with E[d] = 0, κ is the NSE of −r predicting d;
  - ρ = (σ_LN/σ_r)ρ_LN + (σ_B/σ_r)ρ_B (correlations of the parts do not add);
  - symmetric d with r_B = d² − E[d²] gives zero covariance;
  - ideal projection gives ρ = −√R²;
  - exact one-sided Mann–Whitney tail for complete separation of 10 vs 10 is 5.4e-6. Our 9e-5 is scipy's normal approximation with continuity correction (`round12_confirm.py` uses `mannwhitneyu(..., alternative="less")`, asymptotic at n = 10);
  - sign tests 9/10, 8/10, 6/10 give two-sided 0.021, 0.109, 0.754.
- NOT CHECKED by us: the section-level readings of P2, P5, P11, P14 (beyond the abstract), P17, P21, P22, P24–P26, P28 (0.81 under scale freeze), P29, P31–P36, P39–P42.
- Paper revised (`main.tex`, `sections/sweep.tex`, `references.bib`):
  - "sets the sign" → "can reverse the sign";
  - additive noise reported as 6/10;
  - "entirely the final LayerNorm" → "concentrated in";
  - "no covariation" → "almost no linear covariation", with the nonlinear caveat;
  - "removing LayerNorm" → "models trained without LayerNorm";
  - DropHead and residual dropout each compared with no dropout only, with the direct contrast not tested and no equivalence claimed;
  - "amplify damage overall" → "positive total coupling";
  - the ρ split is stated as exact for r and cov, not for ρ;
  - "widely used" ratio → "a squared-error compensation ratio";
  - the test method for p = 9e-5 is stated with the exact value;
  - S7 within-arm sign-test p-values are added, with the arm difference not tested.
  - Credits added: Gupta 2009, Rushing & Nanda ratio warning, Srivastava §10, Poole, Judd & Munro, Murray & Edwards, Zhou (DropHead), Wang and Chhabra hypotheses, Vincent, Barrett, Shaikh.
  - Build: 23 pages, no undefined references.
- Title unchanged pending the author's decision.
- Candidate experiments from the review, not preregistered:
  - shared versus independent noise draws on the skip and deep branches (separates a site explanation from a common-perturbation explanation; cheap, CPU);
  - a direct DropHead-vs-residual contrast with matched rate and site, plus an equivalence test.

## R23.0 — 2026-12-14 — Freeze: shared versus independent noise draws (before any confirmatory run)
- Protocol `R23_protocol.md`, SHA-256 73101108c762d7b55379964f543e45f9f93874ff83927d937b27c70ae206fb4b.
- Script `round23_shared.py`, SHA-256 93791481a48bce7d184a0df3aa1af96ecc3b0cda0de44dc61e68fd93ad89c53b. It imports `round13_mechanism.py` (56401f35…) and `round12_confirm.py` (5867c629…), both unchanged.
- Selftest PASS:
  - at rate 0 every arm trains identically to NONE;
  - sharing pattern correct in each arm (shared, independent, skip-only, deep-only);
  - every noise factor has mean 1.00 and variance 0.25;
  - correlation between independent draws |r| < 0.02;
  - gate 0 passes.
- Before the freeze: one timing run (NONE, seed 99, outside the confirmatory seeds 0–9), S = +0.98, about 5 s. It is not used in any test.
- Prediction (ours, from the cross-term argument in Reviewer A's S2): SHARING_NECESSARY in both families.
- Paper title changed on the author's decision (14 Dec 2026) to "Relay or Counterweight? Downstream Responses to Hidden-Unit and Attention-Head Ablation" (Reviewer A gate-2 proposal).

## R23.1 — 2026-12-14 — Result: shared versus independent noise draws (frozen protocol, run as registered)
- The SHA-256 of the protocol and the script were checked before the run (OK) and are written into `results/round23_shared.json`.
- Gate 0 passed. Total runtime 215 s (cloud CPU). No deviations.
- Per-seed S (median; seeds negative):
  - NONE: +0.63; 0/10.
  - DO_SHARED: −0.44; 9/10.
  - DO_INDEP: +0.47; 0/10.
  - MULT_SHARED: −0.29; 9/10.
  - MULT_INDEP: +0.49; 0/10.
- H23.1 (DO): **SHARING_NECESSARY**.
  - Every SHARED seed lies below every INDEP seed (max +0.19 vs min +0.27).
  - One-sided p = 9.1e-5; two-sided 1.8e-4 (scipy normal approximation; exact one-sided for complete separation 5.4e-6).
- H23.2 (MULT): **SHARING_NECESSARY**, with the same complete separation and the same p values.
- Our prediction held.
- Fit does not explain it. Clean relative MSE: SHARED 0.0051 vs INDEP 0.0040 (DO), and 0.0039 vs 0.0036 (MULT). Same noise law, same layer, similar fit; only the sharing differs.
- Exploratory, no decision rule:
  - DO_SKIP: median +0.42, 4/10 negative, two-sided p = 0.045 vs NONE. Bimodal: six seeds near +0.44, four near −0.44 (one at −0.07).
  - DO_DEEP: median −0.02, 6/10 negative, all values within ±0.3, p = 0.0008 vs NONE. Pushes the coupling to about zero, not to a counterweight.
  - Trajectories (mean over seeds): every arm rises to a relay by step 200 (0.66–0.97). The SHARED arms cross zero between steps 400 and 800 and end at −0.38 (DO) and −0.27 (MULT). The INDEP arms stay at about +0.5.
- Consequence for the paper:
  - The claim "noise on the ablated layer" is too broad: noise of the same law on the same layer, drawn independently for the two paths that read it, leaves a relay.
  - Supported wording: a perturbation shared by the paths that read the layer reverses the coupling.
  - This is the direction predicted by the cross term 2a_i g_i in the first-order penalty. The quantitative second-order account still failed (Failed predictions, item 1).
  - The paper is not yet revised for this result, pending the author's go-ahead.
- Transformer analogy, untested hypothesis only: a head's output is read by both the direct path and every later block, so DropHead perturbs all readers with one draw.

## R19.0c — 2026-12-14 — Precision diagnosis on real text (execution only; no ρ computed)
- `--prepare-data`: 100,073,472 tokens, 71,796 documents, monology/pile-uncopyrighted revision 3be90335…, sha256 2d55ae50….
- `round19_precision_check.py`: sdpa FAIL (gradient 0.44), bf16 FAIL (Δloss 0.42).
- `round19_precision_diag.py` against CPU eager fp32:
  - GPU eager fp32 and GPU sdpa (math) fp32 pass (Δloss ≤ 1.5e-5; gradient ≤ 5.4e-3).
  - AOTriton sdpa: forward correct, backward wrong (gradient 0.44).
  - bf16 is off by 0.42–0.92 nats on every path, including the CPU.
- Consequence: the 10,255 tok/s of R19.0b came from a backward pass that computes wrong gradients, so it cannot be used. Without this check, every R19 run would have trained on wrong gradients.
- Decision (R19_protocol.md §9, second entry): train with eager attention. fp16 with loss scaling (Pythia's own training precision) is added as an option, gated before any fp16 number by |Δloss| ≤ 0.02 and gradient ≤ 0.05. Otherwise fp32.
- `round19_drophead.py` with fp16: selftest PASS in the cloud (fp16 resume bitwise 0.0). `round19_precision_diag.py` with fp16: selftest PASS.

## PAPER-R23 — 2026-12-14 — Paper revised for R23 (author's go-ahead)
- The main two-path claim changed from "where noise enters" to "a perturbation shared by the paths that read a layer". Revised places:
  - abstract and contributions;
  - section title;
  - a new "Shared or independent draws" paragraph and `tables/tab_r23.tex`, generated by `make_tables_r23.py` from `results/round23_shared.json`;
  - Dynamics, the transformer DropHead reading (marked untested), "What we do not claim" (first-order cross-term argument), and Limitations.
- Ledger: H23.1 and H23.2 added. The abstract count is now 25 predictions, 12 failed, 2 partial.
- Transformer section title softened to "mostly the normalization".
- Build: 24 pages, no undefined references (`paper/main_r23_preview.pdf`).

## R19.0d — 2026-12-14 — fp16 rejected; R19 is fp32 eager (execution only; no ρ computed)
- `round19_drophead.py --selftest` on the author's machine: PASS (fp16 resume bitwise 0.0).
- `round19_precision_diag.py`:
  - GPU eager fp16: NaN.
  - GPU sdpa (math) fp16: Δloss 7.0e-3, gradient 0.71.
  - fp16 fails the gate fixed before it was measured.
  - Without the experimental variable the AOTriton kernel is unavailable ("No available kernel").
  - The cause of the NaN is unverified. Hypothesis: the eager path forms q·kᵀ before scaling and overflows in float16.
- `--bench --micro 4 --train-attn eager`: fp32 863 tok/s (peak 8.8 GB), bf16 2070, fp16 3037 (NaN loss).
- Consequence under the frozen rule: fp32 eager. Locally that means pilot ≈ 64 h and confirmatory ≥ 290 h. Venue not decided. Recorded in R19_protocol.md §9 (third entry).

## R24.0 — 2026-12-14 — Freeze: shared versus split DropHead in small transformers (before any confirmatory run)
- Protocol `R24_protocol.md`, SHA-256 87ee720c60bc0bd547a42328dc3284df74dd0a853f7b3794eaafd01bf7954fc1.
- Script `round24_shared_tfm.py`, SHA-256 d417fe4ca06726ba7ff104d4507d2bda2d4b24c9bf207e45c4ead0697198f96d.
- Lab `tfm_lab.py`, SHA-256 1b0dc1d16660d5ff8461e600c89fb188d62d6cb6e58c2cd7a8ed7f51f06d6840 (unchanged from R14).
- Selftest PASS:
  - without masks, `forward_masked` equals `Model.forward` (7e-7);
  - shared masks equal DropHead on the residual stream (1e-6);
  - mask counts per layer are correct (shared 1, split 2, independent = number of readers);
  - mean 1.00, variance 0.25, correlation between independent masks |r| < 0.003;
  - bookkeeping 5e-7.
- Before the freeze: one timing run (DH_INDEP, seed 999, 200 steps), not used.
- Prediction: SHARING_MATTERS for H24.1 and H24.2.
- Note on R14, from its own file: DropHead moved c_dr_blocks (unnormalised), not rho_blocks, which stayed within ±0.05 in every arm. The primary endpoint here is therefore c_dr_blocks.

## R24.1 — 2026-12-14 — Result: shared versus split DropHead in small transformers (frozen protocol, run as registered)
- The first line of the results file carries the protocol, script and lab SHA-256, identical to R24.0. 40 runs in 3,290 s on cloud CPU. No deviations.
- Gate T0: bookkeeping max 7.6e-6 (PASS).
- Every run reached accuracy ≥ 0.97. The minimum, 0.973 (NONE, seed 110), is above the 0.9 flag.
- Primary endpoint, seed-median c_dr_blocks (median over seeds; seeds negative):
  - NONE: +0.25; 2/10.
  - DH_SHARED: −0.03; 6/10.
  - DH_SPLIT: +0.21; 2/10.
  - DH_INDEP: +0.16; 0/10.
- Replication gate: DH_SHARED < NONE, p = 0.0029 (PASS; R14 gave +0.04 vs +0.29, p = 0.003).
- H24.1 (SPLIT): SHARED < SPLIT, p = 0.0070 → **SHARING_MATTERS**. SPLIT vs NONE p = 0.45.
- H24.2 (INDEP): SHARED < INDEP, p = 1.2e-4 → **SHARING_MATTERS**. INDEP vs NONE p = 0.19.
- Our prediction held.
- Secondary measures, no decision rule:
  - rho_blocks: SHARED −0.08 vs NONE −0.01 (two-sided p = 0.001); SPLIT −0.02 (p = 1.0); INDEP +0.004 (p = 0.054).
  - The LayerNorm term strengthens under all three DropHead arms (c_dr_ln −0.86 / −0.89 / −0.91 vs −0.76). The total rho is more negative in all three (−0.39 / −0.30 / −0.29 vs −0.17).
  - The LN effect therefore does not need sharing; the block effect does.
- Trajectories (median c_dr_blocks): every arm starts positive (+0.39 to +0.71 at step 100). SHARED drops to about 0 by step 500 and stays there; SPLIT and INDEP dip at step 500 and recover to +0.23 and +0.19.
- Consequence: the shared-perturbation rule of R23 transfers from two-path networks to the block term of small transformers. Splitting only the direct readout from the downstream sublayers is enough to remove the block effect of DropHead.
- Paper not yet revised for R24.

## R25.0 — 2026-12-14 — Freeze: gradient noise and weight noise as shared perturbations (before any confirmatory run)
- Protocol `R25_protocol.md`, SHA-256 2e70cde72fc2f8faf7f92d8c982806e0ccfeb9c6e61866300537f5cf640f9e41.
- Script `round25_sgd_noise.py`, SHA-256 7dc2f9040eec4551bd18d0ff544ff32eb4c0ce5edae16df25d4a601dce0840a1. It imports `round12_confirm.py` and `round13_mechanism.py`, both unchanged.
- Selftest PASS:
  - at weight-noise scale 0 every arm trains identically to B16;
  - noise factor mean 1.00, variance 0.25;
  - the forward pass without noise equals the plain network;
  - each noise site moves the output;
  - gate 0 passes.
- Timing runs before the freeze (B2, B256, WN_W1; seed 99): S values were not printed and are not used.
- Expectation for H25.1: no counterweight at batch 2. Prediction for H25.2: SUPPORTED.

## R25.1 — 2026-12-14 — Result: gradient noise and weight noise (frozen protocol, run as registered)
- SHA-256 checked before the run (OK) and written into `results/round25_sgd_noise.json`. Gate 0 passed. Runtime 177 s. No deviations.
- Per-seed S (median; seeds negative; clean relative MSE):
  - B16: +0.53; 0/10; 0.0008.
  - B2: +0.62; 0/10; 0.0068.
  - B256: +0.78; 0/10; 0.0001.
  - WN_W1: −0.26; 8/10; 0.0170.
  - WN_V1: −0.01; 6/10; 0.0008.
  - WN_W2: +0.77; 0/10; 0.0016.
- **H25.1: NO_EFFECT**, as expected. B2 vs B256 p = 0.76, and the medians are not ordered. Minibatch gradient noise, from batch 2 to 256, produces no counterweight in two-path networks.
- **H25.2: NOT_SUPPORTED** under the frozen rule.
  - The upstream part held: WN_W1 is negative in 8/10 seeds (p = 1.6e-4 vs B16).
  - WN_W2 stays a relay (0/10).
  - WN_V1 (noise on the direct-path weights only) is negative in 6/10 seeds, above the limit of 5, with median −0.006. It moves the coupling to about zero, as dropout on the direct path did in R23 (DO_SKIP), not to a clear counterweight.
- Caveat: WN_W1 also fits worse (0.017 vs 0.0008).
- Consequence:
  - Forward-pass weight noise upstream of a layer acts like shared activation noise.
  - Minibatch gradient noise does not, in this setting.
  - The source of Pythia's block counterweights remains open. Gradient noise at this scale is not it.

## PAPER-R24 — 2026-12-14 — Paper revised for R24 and R25
- R24 enters the abstract, the contributions and the transformer section: a new paragraph, "Only a shared mask moves the blocks", with `tables/tab_r24.tex` generated by `make_tables_r24.py` from the result file.
- The earlier DropHead reading, which was untested, is now tested.
- R25 enters the open-problem paragraph: gradient noise is not it at our scale; upstream weight noise acts as shared; the direct-readout weight-noise rule failed.
- Ledger: H24.1, H24.2, H25.1 and H25.2 added. The abstract now reads 29 predictions, 13 failed, 2 partial (counted from `tab_ledger.tex`).
- Build: 24 pages, clean (`paper/main_r25_preview.pdf`).

## R26.0 — 2026-12-14 — Freeze: unit-specific versus correlated shared noise (before any confirmatory run)
- First design dropped before any coupling was computed. Superposition by width (h1 of 8 vs 64 units on 32 sparse features, teacher Σ ±x²; `round26_superposition.py`, kept unrun).
  - Design pilot (seed 999; representation and fit only, no S): both widths represent all 32 features, with similar fit (0.071 vs 0.072).
  - Units are polysemantic in both (median load 25 vs 20 features per unit).
  - The manipulation does not isolate superposition.
- Replacement question: does a shared perturbation need to be unit-specific? R13 input noise is shared but correlated across units and gave a relay (+0.88).
- Protocol `R26_protocol.md`, SHA-256 5a0cd5b77074eeda16a8315280ea13f6e26e917edbfc5fc7546e1afedca450d5.
- Script `round26_unit_specific.py`, SHA-256 e231e8b814adee3c09fd8aa491d48e3b0c3db3cf34b4e8ea0060b5d9a801cc9e.
- Selftest PASS:
  - per-unit noise variance 1.00 in every arm;
  - IND: rank 16, mean |off-diagonal correlation| 0.002;
  - LOWRANK: rank 2 (mean |r| 0.67);
  - FULLCOR: rank 1;
  - training is deterministic;
  - gate 0 passes.
- Prediction: UNIT_SPECIFIC_NEEDED for LOWRANK and FULLCOR.

## R26.1 — 2026-12-14 — Result: unit-specific versus correlated shared noise (frozen protocol, run as registered)
- SHA-256 checked (OK) and written into `results/round26_unit_specific.json`. Gate 0 passed. Runtime 144 s. No deviations.
- Per-seed S (median; seeds negative; clean relative MSE):
  - NONE: +0.45; 1/10; 0.0006.
  - IND: −0.48; 10/10; 0.0041.
  - LOWRANK: +0.34; 3/10; 0.0015.
  - FULLCOR: +0.29; 3/10; 0.0090.
- Replication gate PASS (IND 10/10).
- **H26.2 (LOWRANK): UNIT_SPECIFIC_NEEDED** (p = 1.2e-4 greater than IND).
- **H26.3 (FULLCOR): UNIT_SPECIFIC_NEEDED** (p = 6.6e-4).
- Our prediction held.
- Fit does not explain it: FULLCOR fits worst (0.009) and is still a relay.
- Combined with R23–R25, every result so far fits one statement: the counterweight appears when the training perturbation of a unit is shared by the paths that read it AND independent of the other units.
  - Fit: R12, R13 and R23 dropout and multiplicative noise; R25 W1 weight noise; R24 DropHead (independent per head).
  - Not fit: R13 input noise (correlated across units); R23 independent draws per path; R25 gradient noise.
- Consequence for superposition: interference correlated across units is not expected to produce counterweights by itself. That hypothesis now needs a unit-specific mechanism.

## R27-review — 2026-12-14 — Reviewer A design review of the R27 draft: REDESIGN (draft not frozen, not run)
- Input: `REVIEW_A_R27.md`.
- Reviewer A's simulation (`sim.py` extracted from the review) was rerun in the cloud (Python 3, NumPy, single-thread BLAS). The printed output is identical to the review's, line for line.
- Accepted, logic checked by us:
  - **Fatal 1.** At fixed peers, the PRED and RES edits both move the head away from the same conditional prediction m(u). A reader B = −aᵀ(z − m(u)) opposes every head-only change equally, so a perfect peer-reference canceller gives Δ = 0. The draft kill rule would reject it.
  - **Fatal 2.** With a fixed, untrained linear reader, ρ depends on the covariance of the perturbation. Two components with different covariance give Δ = ±1.82, and norm controls and direct-effect matching still pass. Δ ≠ 0 therefore does not show learned opposition.
  - **Point 3.** A frozen model cannot show why training produced its reader. That needs a randomized training contrast, which R23–R26 provide in small networks.
  - **Correction.** The R27 draft's §1 omitted the failed R25 direct-readout arm. The registry already had it.
- The informative test (Reviewer A answer 5.4) is the peer-reference derivative. Move the peers along their natural deviation and read the block response against the target's predicted direct effect:
  - a peer-reference reader predicts gains (own −k, peer +k, joint 0);
  - blanket suppression of the target predicts (−k, 0, −k).
- VERIFIED by us:
  - Engels, Riggs & Tegmark 2410.14670 (TMLR): the error is split into a linearly predictable part and a nonlinear part. The abstract confirms the split; the separate intervention on the linear part was not confirmed from the abstract.
  - Wrona 2612.06206 (3 Dec 2026) exists as described.
  - PolyPythias is 2503.09543 (our bib is correct). Whether it flags 410M seeds 3 and 4 was not confirmed from the abstract.
- NOT CHECKED by us: Shah's dissertation Ch. 3, McDougall et al. §4.2, Haj Ahmed control (e) details.
- Next, before any Pythia run: R28, a fingerprint in small networks whose training cause is known.

## R28.0 — 2026-12-14 — Freeze: peer-reference fingerprint in networks whose training cause is known (before any confirmatory run)
- Protocol `R28_protocol.md`, SHA-256 733cdfbd318c9323580d657ebfb136cc30ebb8d5773a5ba220854b4ef3a77020.
- Script `round28_fingerprint.py`, SHA-256 311323a7839d5486a956e70f5485475f9d365e791c586221b8a67bc52abefadf. It imports `round12_confirm.py` (SHA-256 5867c6296691f6b0dd6c3d2e4cf8c621d931f6b6d7d75b8dd2153155b1252787), `round13_mechanism.py` (56401f35594c4e9af47ca3bab9fe091396afd1fe63a5cc0a605b8640fc57e19b) and `round26_unit_specific.py` (e231e8b814adee3c09fd8aa491d48e3b0c3db3cf34b4e8ea0060b5d9a801cc9e, equal to R26.0).
- Reads `results/round26_unit_specific.json`, SHA-256 71b659d9176abbb3fb74215f316854142c6d44ac0a669a53b18e0c9703a5e358.
- Run environment: a cloud CPU machine, CPU, torch 2.15.0. Before the freeze, `round26_unit_specific.py` was rerun there: every S equals the author's R26 file exactly (max |ΔS| = 0).
- Changed from the R28 plan in HANDOFF_R28. The plan's statistic regressed the peer response on the target's predicted direct effect (peer_P). When the peers have readers of their own, their responses enter that regression, so peer_P is confounded. The primary statistic is now Q = (b_joint − b_own)/|b_own|, with an exact-manifold reference C = κ_N − κ_T. peer_P is kept as H28.4.
- Design pilot (seed 999; trained-network gains not computed):
  - L evaluation R²: 0.89–1.00 (NONE), 0.999–1.00 (IND).
  - Planted perfect denoiser: Q = 0.59–0.87, peer_P mixed in sign (−0.21 to +0.43).
  - The threshold Q ≥ 0.3 was set from these planted values.
- Selftest PASS:
  - gate 0;
  - planted BLANKET, RELAY, ANCHOR and DENOISE readers exact to 1e-6;
  - finite-difference gradient error 3e-10;
  - tangent projector checks;
  - S reproduces `measure`.
- Predictions: H28.1 SUPPORTED, H28.2 SUPPORTED, H28.3 SUPPORTED. For H28.4, NOT_SUPPORTED or INTERMEDIATE expected.
- Not reviewed by Reviewer B or Reviewer A before the freeze. The author gave the go-ahead to start R28; the run takes minutes and costs nothing.

## R28.1 — 2026-12-14 — Result: peer-reference fingerprint (frozen protocol, run as registered)
- SHA-256 checked before the run (OK) and written into `results/round28_fingerprint.json`. Gate 0 passed. Runtime 116 s (cloud CPU). No deviations.
- Replication gate PASS: all 40 retrained S equal the R26 file (max |ΔS| = 0). Fit gate PASS: median peer-map R² 0.999 (IND).
- **H28.1 NOT_SUPPORTED:** 5/10 IND networks with Q ≥ 0.3. Median Q 0.31.
- **H28.2 NOT_SUPPORTED:** 5/10 IND networks with C > 0.
  - Median κ_N 0.97 and κ_T 1.02, C −0.04.
  - IND downstream paths oppose the direct path equally on and off the input manifold, about fully (κ ≈ 1). That is the blanket pattern, not denoising.
- **H28.3 NOT_SUPPORTED:** Spearman(D, C) over 40 networks 0.30, p = 0.062.
- **H28.4 NOT_SUPPORTED:** 5/10 with peer_P > 0, as expected from the pilot.
- Our predictions H28.1–H28.3 failed. The account in §Purpose was wrong: independent multiplicative noise moves h1 along the manifold as well as off it, so there is no reason for the correction to be off-manifold only.
- Descriptive, other arms (median C; networks with C > 0):
  - NONE +0.12 (6/10);
  - LOWRANK +0.50 (9/10);
  - FULLCOR −1.36 (0/10): κ_T 1.35, κ_N −0.04, so it opposes on the tangent side only.
- **Exploratory, post hoc** (not preregistered; `round28_explore_noise_subspace.py`, output `results/round28_explore_noise_subspace.json`).
  - κ was recomputed inside the per-example span of the training noise, diag(h1)M, and outside it.
  - LOWRANK: κ_in median 1.02 (0.79–1.09), κ_out 0.29; κ_in > κ_out in 9/10.
  - FULLCOR: κ_in 1.17 (0.97–1.95), κ_out 0.12; 10/10.
  - IND (noise spans everything): κ 0.98 (0.28–1.47).
  - Candidate reading, to be tested on fresh seeds before any use: the downstream path cancels the direct path inside the subspace where training noise entered, so the network's output becomes insensitive there. An ablation is a counterweight when the ablated direction lies inside that subspace. This would cover R26 (IND spans every e_i; rank-1 and rank-2 do not), R13 input noise and R23 independent draws.
  - A unit-level test of the same idea, the noise share of e_i against the unit's opposition, gave ρ = 0.00 (LOWRANK+FULLCOR, 80 units). The ablation part of the reading is therefore not supported by this crude measure.
- Consequence: the peer-reference (denoising) account of counterweights fails where the training cause is known. Q and peer_P are not validated for R27 v2. Do not run R27 v2 as planned.

## R29-review — 2026-12-14 — Reviewer B review of the R29 draft v1 (`REVIEW_B_R29.md`): v1 replaced by draft v2 (not frozen, not run)
- **Reviewer B's code, rerun in the cloud** (NumPy/SciPy, `python -I`):
  - §1.3 EQUI training script: identical output (EQUI(0.99) 5/10 negative, median S −0.188; EQUI(0.5) 10/10; p = 0.0070).
    - Its setting is not ours: a 16-hidden teacher, NumPy initialisation, and S as the median over the top 4 by |a1|·std.
    - Its seeds 10–19 have therefore been seen; R29 v2 uses fresh seeds 20–29.
  - §3 constructions: identical. Cancelling one strong direction gives weighted κ_in 0.99 but unweighted 0.06; co-scaling a1 against B gives κ_in 0.99–1.00 with the network unchanged.
  - §4: identical. float32 QR at saturation leaks trace 2 into the normal space; NORMAL/TANGENT noise energy ratio 1.94.
  - §2 code: same conclusions. The pooled null ρ is 0.7527 here against Reviewer B's 0.7510.
  - §6 code: same except one number. P(NOT_SUPPORTED) under a pure k = 16 step is 2.2% here, against Reviewer B's 0.2%. The conclusion is unchanged.
- **Derivations checked by us:**
  - EQUI(0.5) conditional innovation variance 17/32·σ² h² > IND_HALF's σ²h²/2;
  - inverse-eigenvalue weighting of the range-projector diagonal;
  - non-identifiability of κ under a1/B co-scaling;
  - redundancy of the p < 0.01 clauses given the ρ cut-offs (t = 4.40 and 4.42).
- **Accepted:**
  - H29.3 v1 uninformative;
  - weighted κ_in not evidence;
  - NORMAL/TANGENT confounded;
  - H29.5 v1 ecological;
  - equivalence from p ≥ 0.05 invalid;
  - IND contaminating the rank dose;
  - unguarded division by a1_i (R28 outliers −70.114 and +31.986 verified in the JSON);
  - κ_in/κ_out on different footings;
  - selftest skipping NORMAL/TANGENT variance;
  - in-sample and ungated fit;
  - NaN in JSON;
  - `R28_protocol.md` not attached.
  - Also accepted: a1 is trained jointly. Our brief's phrase "a fixed direct readout" was wrong.
- **Rejected:** §5.1 top-unit seed mismatch. `top_units` adds 300 internally, so 600 + s and 900 + s draw the same data. S was checked equal to `measure` on 6 networks, and in the R28 selftest.
- **Sources opened by us:**
  - Bishop 1995 (PDF copy): noise is on the inputs only, "zero mean, and to be uncorrelated between different inputs" (§2, before Eq. 9).
  - Wager, Wang & Liang 1307.1493: GLM scope.
  - McGrath et al. 2307.15771: effects "occur even in language models trained without any form of dropout".
  - Rushing & Nanda 2402.15390: abstract.
  - Ahmad, Seth & Sankarapu 2610.02173: already in this registry; the page shows no training-origin account.
  - Wei, Kakade & Ma 2002.12915 (ICML 2020): exists.
- **NOT CHECKED:**
  - Poole et al. 1406.1831 W Σ Wᵀ quote (absent from the abstract);
  - Webb 1994; Grandvalet et al. 1997; Huang et al. 2016; Fan et al. 2019;
  - the Mahendrakar 2026 Zenodo item;
  - every number from Reviewer B's unshown `run_experiments` (TANGENT 3/10, IND κ 0.845, IND_HALF 0.794, the R29 pooled ρ 0.389 and within-arm values).
- Inference only, not accepted as fact: Reviewer B's statement that Pythia's natural variation perturbs heads only along the activation manifold.
- **Draft v2 (`R29_protocol.md`, `round29_span.py`, selftest PASS)** tests the span rule against the innovation rule, φ_i = 1/(C⁻¹)_ii:
  - rank dose RANK2–12;
  - EQUI99 against IND;
  - a within-network MIXED arm (8 IND units, 8 EQUI99 units);
  - the full-span φ dose IND/EQUI50/EQUI90/EQUI99.

## R29v2-review — 2026-12-14 — Reviewer B review of R29 draft v2 (`REVIEW_B_R29v2.md`): v2 not frozen, to be redesigned
- **All four code blocks rerun in the cloud (NumPy/SciPy, `python -I`): outputs identical to the review, line for line.**
  - Reviewer B's training simulations use NumPy seeds 100–119, our teacher and our architecture, NumPy initialisation and its own Adam. Our torch seeds 20–29 remain unseen.
  - Simulation results:
    - EQUI99: 3/10 negative under `measure`;
    - RANK k dose: ρ = −0.40 (RANK12 6/10);
    - MIXED: 7/10 (sign p = 0.17).
  - MIXED confounds:
    - median ‖a1_B‖²/‖a1_A‖² = 2.91;
    - 36/40 of the top-4 units in block B;
    - R²(h_A | h_B) = 0.983.
  - Pooled centred block correlation: MIXED 17/20, Wilcoxon p = 0.0004; IND 11/20 and EQUI99 10/20 (nulls).
- **Derivation checked by us:** a spectral Tikhonov reader K(τ) = Σ(Σ+τI)⁻¹ gives K_ii = Σ_r u²_ir λ_r/(λ_r+τ), an arithmetic mean of bounded ridge factors. The innovation fraction σ²φ_i is a harmonic mean of the eigenvalues, with 1 − K_ii ≈ τ/(σ²φ_i) to first order.
  - The two agree in order on the equicorrelated family, so H29.2–H29.4 cannot separate them.
  - They differ on singular C (the RANK dose).
  - τ = 0.032 in Reviewer B's code is hard-coded. How it was chosen is NOT CHECKED, and it may be fitted to the outputs.
- **Accepted:**
  - H29.1–H29.4 cannot separate the innovation rule from spectral Tikhonov except on RANK.
  - A width-4 null-mode threshold rule can mimic the innovation predictions; a RANK14/15 arm would separate them.
  - MIXED is confounded (block migration and duplication). Use a random block assignment per seed and a pooled centred correlation.
  - H29.4 reuses the H29.2 arms: the step artefact again.
  - SUPPORTED at 8/10 has sign p = 0.055.
  - The H29.2 margin of 0.15 is about 1.15 SD.
- **Code bugs, all reproduced:**
  - only IND is gated for collapse;
  - NaN slips through `np.median`;
  - `innovation_fraction` returns 0 for every unit when any block is singular, and hard-codes the width;
  - the QR in `kappas` has no rank check;
  - the `binomtest` count ignores ties.
- **Not checked:** the Nguyen et al. 2102.07927 and van der Maaten et al. 2013 quotes; the Poole et al. quote, which is absent from the abstract.
- **Inference only:** applying an innovation account to Pythia (dropout = 0; McGrath et al. verified earlier).

## SELECTION-check — 2026-12-14 — Post hoc: the unit-selection rule of `round13_mechanism.measure` and earlier toy verdicts (exploratory, not preregistered)
- **Finding from the Reviewer B review, verified on our own networks.**
  - `measure` picks its top-4 units by post-compensation damage, E[(y_full − y)²]. A counterweighted unit lowers its own post-compensation damage, so the selection is conditioned on the outcome and favours relays.
  - Pythia rounds select by frozen damage E[d²] (`round17_pythia.select`, `relaycw.select_heads`) and are not affected.
- **Method.** Deterministic retraining of the original networks (torch, cloud). For each network, S is computed three ways:
  - (a) `measure` (asserted equal to `measure` to 1e-9);
  - (b) top-4 by frozen damage;
  - (c) all 16 units weighted by frozen damage.
  - Scripts: `round26_selection_check.py`, `selection_reanalysis.py`. Results in `results/round26_selection_check.json` and `results/selection_reanalysis_{r13,r23,r25}.json`.
- **Median S (number negative of 10) as (a) | (b) | (c):**
  - **R26:**
    - NONE +0.45 (1) | −0.02 (5) | +0.06 (4);
    - IND −0.48 (10) | −0.85 (10) | −0.71 (10);
    - LOWRANK +0.34 (3) | −0.43 (9) | −0.18 (9);
    - FULLCOR +0.29 (3) | −0.19 (8) | −0.24 (9).
  - **R23:**
    - NONE +0.63 (0) | +0.36 (3) | +0.26 (2);
    - DO_SHARED −0.44 (9) | −0.83 (10) | −0.71 (10);
    - DO_INDEP +0.47 (0) | +0.51 (0) | +0.46 (0);
    - DO_SKIP +0.42 (4) | −0.12 (7) | −0.04 (5);
    - DO_DEEP −0.03 (6) | −0.01 (5) | +0.03 (4);
    - MULT_SHARED −0.29 (9) | −0.78 (10) | −0.66 (10);
    - MULT_INDEP +0.49 (0) | +0.55 (0) | +0.50 (0).
  - **R25:**
    - B16 +0.53 (0) | +0.43 (1) | +0.48 (0);
    - B2 +0.62 (0) | +0.33 (0) | +0.56 (0);
    - B256 +0.78 (0) | +0.36 (0) | +0.46 (0);
    - WN_W1 −0.26 (8) | −0.42 (10) | −0.40 (10);
    - WN_V1 −0.01 (6) | −0.08 (6) | −0.06 (6);
    - WN_W2 +0.77 (0) | +0.77 (0) | +0.80 (0).
  - **R13** (the retraining reproduces the reported INPUT +0.88; other arms not compared with the archived file):
    - NONE +0.44 (2) | −0.14 (7) | +0.15 (3);
    - DO −0.52 (10) | −0.83 (10) | −0.74 (10);
    - MULT −0.42 (10) | −0.80 (10) | −0.69 (10);
    - ADD −0.46 (6) | −0.68 (10) | −0.60 (10);
    - INPUT +0.88 (0) | +0.56 (1) | +0.59 (0);
    - H2DO +1.00 (0) | +0.52 (0) | +0.88 (0).
- **Robust to selection:**
  - shared vs independent draws per path (R23: shared counterweight, independent relay, in both families);
  - batch noise is a relay (R25);
  - W1 weight noise is a counterweight, W2 weight noise a relay (R25);
  - input noise is a relay (R13);
  - h2 dropout is a relay (R13);
  - dropout, multiplicative and additive h1 noise are counterweights (R13).
- **Not robust:**
  - **R26's H26.2/H26.3 (UNIT_SPECIFIC_NEEDED).** Under neutral selection, rank-1 and rank-2 correlated noise give counterweights (8–9/10). The registered verdicts stand as computed with the frozen instrument, but the "independent across units" part of the rule rests on the selection rule and is withdrawn as a general claim.
  - The NONE baseline as a relay: under frozen selection it is near zero (R26 5/10, R13 7/10 negative).
- **Consequences:**
  - The paper text on R26 and the ledger need a selection-sensitivity note before any use.
  - R29 must use an outcome-independent unit selection as primary.
  - The surviving rule is part (a), sharing between readers. Input noise (R13) remains a shared perturbation that gives a relay, and is now the case to explain.

## R29v3-review — 2026-12-14 — Reviewer B review of R29 draft v3 (`REVIEW_B_R29v3.md`): v3 not frozen; the quantitative τ-law track is set aside
- **Both code blocks rerun in the cloud (NumPy/SciPy, `python -I`, seeds 100–109): output identical to the review.**
- **Verified, from the rerun:**
  - With τ fitted on IND, the law's median predictions match the observed medians on 9 arms (ρ = 0.92, MAE 0.107).
  - Six baselines that are not the law also pass H29.1. Four beat it on MAE, including a network-blind C-only ridge (MAE 0.099) and a hard spectral step (0.096). H29.1 therefore cannot validate the law.
  - The law's structure is violated:
    - observed γ > 1 in 4/10 IND networks (the law bounds γ̂ < 1);
    - on RANK2, observed γ = 0.215 against the law's τ→0 ceiling of 0.042 (7/10 networks above the ceiling);
    - ‖ḡ‖/‖a1‖ ≈ 2.1 where the law needs < 1.
  - τ is unstable: a bootstrap over IND networks gives no τ in 28.8% of draws and a 363× 95% interval. Calibrating on another arm changes the verdicts.
  - INPUT: first-order Σ has rank 8 against 16 exactly, and moves γ̂ by +0.19 at σ_x = 0.5. INPUT_FOLLOWS_LAW is unreachable when γ_INPUT < −0.15.
  - H29.4's all-three rule has 0.9% power under Tikhonov-like rates and 24% false INNOVATION_SUPPORTED under a coin-flip null.
  - H29.3 passes 96.4% of the time with within-arm pairing destroyed.
  - Frozen-damage top-4 selection is still endogenous (top units carry 58–79% of ‖a1‖²). S_weighted tracks γ better within arms (mean ρ −0.63 against −0.50).
  - Code bugs, all reproduced: no collapse gate on H29.3; NaN checks miss S_weighted and the spectra; a median-level collapse gate; `finite()` types; `strip()` on np.bool_, tuples and arrays; τ fits at the grid boundary accepted.
- **Derivations checked by us:**
  - The stated minimiser is degenerate when a1 is also free.
  - A linear quadratic split of the two paths gives g = +(τ1/τ2)a1, a cooperative relay, never a counterweight.
  - Reviewer B's Stein-lemma argument (the direct path is linear and unbounded, the downstream path saturates and is bounded) is a derivation sketch. Its conclusion a1* ≈ −(G_h+Σ̄)⁻¹E[Σ g̃] is INFERENCE, not checked numerically by us.
- **Not checked:** the Arora et al. 2021 and Wei et al. §4.1 quotes. Prior work linking training-noise covariance to compensation after ablation: not found in the sources searched (Reviewer B).
- **Decision (proposed for the author's approval):** stop fitting a quantitative τ-law on arm medians; it is not identifiable at this scale. The next candidate is a mechanism with a direct manipulation: the asymmetry between a linear direct path and a saturating downstream path under shared noise.
- **Process change:** before any external review, run our own design pilot on non-confirmatory seeds (200 and above). It checks that each hypothesis can reach every verdict, and compares against at least one non-law baseline.

## R29v4-review — 2026-12-14 — Reviewer A review of R29 draft v4 (`REVIEW_A_R29v4.md`): v4 not frozen; Reviewer A's revised design to be implemented as v5
- **All eight evidence scripts (E1–E8) were rerun in the cloud** (torch 2.15.0, NumPy 2.5.3, SciPy 1.18.1, 2 threads, seeds 300–309 and 1000–1039, about 660 networks).
  - The printed output is identical to the review line for line, except one 4th-decimal float difference, a printed −0.0000 vs 0.0000, and float64 round-off at the 1e-14 level.
  - Pool size was changed from 6 to 2; results are per-seed deterministic.
  - No confirmatory seed (20–29) was used. Hashes of our supplied files match those Reviewer A printed.
- **Verified (rerun):**
  - **The equal initial split controls the sign.** Equalising the initial readout split at a fixed initial function changes linear SHARED from 8/10 to 0/10 negative S (40/40 in the stress cohort). The free split does not select opposition by itself; the surviving initial contrast does.
  - **Opposition is not protection.** Aggregate output protection K > 0 occurs in 1/10 linear and 0/10 tanh SHARED networks, and in 6/40 and 9/40 in the stress cohort, while opposition C > 0 occurs in 8–10/10.
  - **A specific control.** A penalty on the difference Q₋ = Q(a − g) reverses opposition (C −0.998 linear, −0.30 tanh). An extra penalty on the sum Q₊ preserves it (C +0.17 linear, +0.49 tanh). This holds in both branch families and in 40/40 stress seeds for direction.
  - **Our decay arm was confounded:** the tanh high-dose fit ratio is 3.9–6.4 and saturation falls to 0.
  - **The draft verdict code passes degenerate inputs:** all −1 → all 0 gives SUPPORTED, as does a non-monotone dose.
  - **Joint fit and direction for linear G** passes only 28/40.
- **Derivations checked by us:**
  - Linear identity: E L = (tᵀh + c − y)² + ((1+r)/2)Q_h(t) + ((1−r)/2)Q_h(z), with t = a + g and z = a − g. SHARED (r = 1) prices only the sum; INDEP (r = 0) adds Q(z)/2.
  - Finite-noise identity: E L_sh − E L_ind = 2aᵀΣE[∇B(h+ε)]. Checked by quadrature in E7, which matches to 8 decimals.
  - The exact reparameterisation symmetry a' = a + v, W' = W − uvᵀ/‖u‖².
- **Sources opened by us:**
  - The Pythia weight decay is **0.1**: the EleutherAI/pythia issue #132 comment by H. Schoelkopf, "we used 0.1 for weight decay, matching the config files", and `models/70M/pythia-70m.yml` (weight-decay 0.1, dropout 0, betas [0.9, 0.95], lr 1e-3, min_lr 1e-4, 143,000 iterations). The paper's Table 6 value of 0.01 is an error.
  - Helmbold & Long (COLT 2017): dropout training "produces negative weights" in ReLU networks with quadratic loss. This is prior work on negative weights under dropout.
  - McGrath et al. (2023), p. 17: the "natural dropout" conjecture for the Hydra effect.
- **Not checked by us:**
  - Pal et al. (CVPR 2020), Lemma 10 (generalized mask covariance as the deterministic penalty);
  - Du, Hu & Lee (2018);
  - Jin & Montúfar (JMLR);
  - Shi et al. (NeurIPS 2022);
  - the NeoX/Apex source lines on AdamW-mode;
  - the decayed-parameter exposure 7.40.
- **Consequences:**
  - v4's mechanism statement is revised: sharing changes which splits are penalised, and initialisation and optimisation select the observed split.
  - "Counterweight" (opposition, C) and "repair" (protection, K) are reported separately; the toy data show opposition without protection.
  - The covariance penalty itself is prior work (Pal et al., per Reviewer A; to be checked). The candidate contribution is the controlled demonstration only. No priority claim on the ingredients.
- **Next:** implement Reviewer A's revised design as R29 v5, with its own selftest, planted controls and gates, freeze it, then run on seeds 20–29. The design has 16 arms, readouts C/K/T/D, sequential verdicts at 9–10/10, and a fit qualification.

## R29v5-freeze — 2026-12-14 — R29 v5 (Reviewer A's revised design) frozen before any confirmatory run
- **Hashes (SHA-256):**
  - `R29_protocol.md` (v5): d9a60dc5aff65b34d4350b924bcb8be2b3c02f6eba1c5699e4081ade44f59cd1
  - `round29v5.py`: fe8c567ec0208611ae57806b940ad80f5046007b97a63ba14b22976ee14836e5
  - `round12_confirm.py`: 5867c6296691f6b0dd6c3d2e4cf8c621d931f6b6d7d75b8dd2153155b1252787
  - `R29v5_hashes.json`: 9466eb81a72e7cfa55d44a9557d80662c1961047ef8ac2ca3b637298bf990705
- The v4 draft is kept as `R29_protocol_v4_draft.md`.
- **Environment:** a cloud CPU machine, Python 3.13.18, torch 2.15.0 (PyPI build, run on CPU, one thread per process, two processes), NumPy 2.5.3, SciPy 1.18.1.
- **Selftest: PASS** (19 checks; list in protocol §6), including noise replay, one-step decay on every tensor, the float64 and float32 equal-split checks, planted controls (relay twin, antisymmetric split, silent branch, r = −3d) and verdict fixtures for every row.
- **Implementation check against an independent implementation:** on seeds 300–309 (already seen) our code reproduces Reviewer A's E2 medians of S_weighted, C, K, T, D, hidden energy, A, B₂ and fit to 4 decimals in all 15 shared arms.
- **Design pilot on fresh seeds 400–409 (exploratory, outcomes seen before the freeze):**
  - H29.1, H29.2a, H29.2b, H29.2d 10/10 FIT_COMPARABLE; H29.2c 10/10 FIT_UNRESOLVED (6/10 joint); H29.3 5/10; H29.4 2/10.
  - Null replicates (same arm, second noise stream): the L event fired 0 times in 60 comparisons.
  - All records valid, no path collapse.
- **Choices where Reviewer A's text was open:** protocol §9 (seven items).
- **Stated before the run (inference):** H29.1–H29.2d SUPPORTED, H29.2c FIT_UNRESOLVED, H29.3 near the 5/6 boundary, H29.4 NOT_SUPPORTED.
- Confirmatory seeds 20–29 have not been trained at the time of this entry.

## R29v5 — 2026-12-14 — confirmatory run on seeds 20–29 (`results/round29v5.json`, frozen protocol R29v5-freeze)
- Run from the D copies of the frozen files; the output records the hashes d9a60dc5… (protocol), fe8c567e… (script), 5867c629… (`round12_confirm.py`), identical to the freeze entry. Gate 0 and selftest PASS in the run process. 160 networks, 236 s, two processes.
- All 16 arms valid; no path collapse; maximum held-out fit 0.042; matched-minus-crossed identity error ≤ 4·10⁻¹⁶.
- **Verdicts (sequential):**
  - **H29.1 SUPPORTED** 10/10, FIT_COMPARABLE (9/10 joint; seed 22 fails the S–I fit check by 0.0121).
  - **H29.2a SUPPORTED** 10/10, FIT_COMPARABLE (10/10).
  - **H29.2b SUPPORTED** 10/10, FIT_COMPARABLE (10/10).
  - **H29.2c SUPPORTED** 10/10, **FIT_UNRESOLVED** (6/10 joint; fit fails in 21, 22, 24, 25; maximum |Δfit| 0.0125 for U–G).
  - **H29.2d SUPPORTED** 10/10, FIT_COMPARABLE (10/10).
  - **H29.3 INTERMEDIATE** 7/10 (C_S > 0 in 7/10, S_weighted < 0 in 9/10). The confirmatory sequence stops here.
  - H29.4 (EXPLORATORY): NOT_SUPPORTED 3/10. tanh K_S > 0: 4/10.
  - The "fit held" mechanism condition (H29.2a and H29.2b SUPPORTED and FIT_COMPARABLE) is met.
- **Medians of C (positive = opposition):** linear N −0.63, S +0.11, I −0.98, J −0.97, E −0.30, G −1.00, U +0.26, P +0.28, B −1.00, W −0.94; tanh N −0.21, S +0.60, I −0.32, G −0.27, U +0.63, W −0.68.
- **Medians of K:** linear S −0.09, tanh S −0.31; K > 0 in 3/10 and 4/10.
- **Noisy held-out loss contrast (shared − independent, relative):** negative in the S, U and P arms (linear S −0.0056, tanh S −0.0111), positive in N, I, J, E, G, B, W.
- **What this establishes (inference, within this toy system and readout):**
  - Sharing the perturbation makes the linear split more oppositional than independent draws, at comparable fit.
  - The expected penalty alone reproduces it without injected noise: clean + Q₊ (P) is oppositional in 10/10, and adding Q₋ (B) removes it at comparable fit.
  - The initial split matters: equalising it at a fixed initial function moves linear SHARED to cooperation (median C −0.30) at comparable fit and total sensitivity.
  - Extra pressure on the difference removes opposition and extra pressure on the sum does not, in linear (fit unresolved) and in tanh (fit comparable).
  - Opposition in linear SHARED itself is weak and not reliable (median C +0.11, 7/10). Protection is rare (K > 0 in 3/10 linear, 4/10 tanh): opposition is not repair.
- **Matches the expectation stated at the freeze** (H29.3 landed on the INTERMEDIATE side of the 5/6 boundary).
- **Not established:** that training chooses opposition in general; any statement about Pythia. The checkpoint screen (Reviewer A §5.2) is a separate test.

## R30-pilot — 2026-12-15 — Pythia-70M screen, design pilot (pilot block; exploratory; protocol `R30_protocol.md` draft v1, not frozen)
- Run on the author's machine (RX 7700 XT, ROCm 7.2, torch 2.9.1, transformers 5.21.0, fp32 eager), `round30_screen.py --block pilot`; about 15 min per checkpoint. Output `results/round30_screen_pilot.jsonl` and `_analysis.json`. Selftest PASS in the run process.
- Heads fixed at step1000: L0H0, L1H7, L2H1, L3H2, L4H6; null L5H6. Revision SHAs known and distinct; tensors distinct.
- **Gates:** pass at step0, step1000 and step10000. **Fail at step143000:** path 1.4·10⁻² (limit 10⁻³), precision fp32 vs fp64 2.7·10⁻² (limit 10⁻²), clean-row consistency 4·10⁻⁴ (about 100× the other checkpoints). The fp32 measurement is not precise enough at the final checkpoint. H30.1 is therefore INCONCLUSIVE_GATE on the pilot.
- **Values, regardless of the gate (pilot block, exploratory):**
  - Advantage Δ = C(gradient ±1) − C(rotation ±1): step0 −0.37, step1000 −0.12, step10000 −0.08 [95% −0.115, −0.036], step143000 −0.08 [−0.167, −0.007]. Heads with Δ > 0: 0/5 at both decision steps. **Training-like directions were opposed less than matched random directions, not more.**
  - The rotations themselves are opposed: C_rot 0.46 at step10000 and 0.19 at step143000.
  - H30.2 labels: gradient ±1 is OPPOSITION_WITHOUT_PROTECTION at step10000 (C 0.38, K −0.93) and step143000 (C 0.11, K −3.59). Mean ablation is OPPOSITION_WITH_PROTECTION at step10000 (C 0.68, K +0.43 [0.14, 0.59]) and UNRESOLVED at step143000 (C 0.61, K +0.08 [−0.28, 0.30]).
  - step0: gradient ±1 COOPERATION (C −0.38); mean ablation C 0.03.
- **Reading (inference):** later blocks oppose perturbations of the head write in general, with no selectivity for gradient-derived directions in this pilot. Mean ablation at step10000 is protected, unlike the toy. The toy statement "opposition is not protection" holds here for the gradient family and not for mean ablation.
- **Consequences before any freeze:**
  - The step143000 precision failure must be fixed (candidate: float64 measurement for that checkpoint or for all) and re-checked on the pilot block.
  - As drafted, H30.1 is expected to FAIL on the confirmatory block. Any change to H30.1 made after this pilot must be recorded as an amendment and justified independently of the pilot outcome.

## R30-review — 2026-12-15 — Reviewer A review of the R30 draft and pilot (`REVIEW_A_R30.md`); claims checked by us before acting
- **Reviewer A's verdict:** reject v1 for freezing. Keep H30.1 and its pre-pilot thresholds (origin: R29v4 review §5.2). Repair the measurement and provenance, re-validate on the pilot block, then run once on the reserved block; expected outcome FAIL conditional on valid gates. Stop the causal toy-to-Pythia line at this screen. Spend USD 0. Proposed replacement text for R30 v2 and an exploratory §12 are in the review.
- **Verified by us from `round30_screen_pilot.jsonl` (cloud, our own code):**
  - Step10000 pooled g = −X/A, q = B₂/A, v = q − g²: M 0.59357 / 0.75614 / 0.40381 (K +0.431); MR 0.37413 / 0.67946 / 0.53948; G 0.58859 / 2.10434 / 1.75790 (K −0.927); R 0.50429 / 1.21241 / 0.95810. G has higher opposing gain g than R, but much larger response energy q, so its C is lower and its K worse. The identities C = 2g/(1+q) and K = 2g − q were checked algebraically.
  - L4H6 carries 76.64% of the mean-ablation direct energy at step10000. Without it, pooled K(M) is −0.0536. The equal-weight mean over the five heads is −0.709. Over all 40 eligible heads, K(M) is +0.047 (13/40 positive) and K(G) −0.931 (6/40 positive). At step143000 the all-40 K(M) is −0.697. **The mean-ablation "protection" of the pilot rests mainly on one head.**
  - **Correction to our brief:** K is not unchanged across signs at step1000 (gradient +1: −2.560; gradient −1: −2.439). Our statement "C and K unchanged across doses" was too strong. Approximate stability does not certify linearity.
- **Verified in code:**
  - `round30_screen.py`: `grad_center_max` reports the pre-centering mean, not the centering residual.
  - The precision gate mixes families, includes the null, omits gradient ±1 and uses b = 0 on two documents only. The path-gate denominator is the maximum over windows of the within-window RMS.
  - In `effects`, w·(R_k − R_0) − (d + r) = w·(pre_k − pre_0), so a pre-row difference goes undetected.
  - Records: last step and last header win, and resume matches only the window hash.
  - The heavy bootstrap fixture violates Cauchy (B₂ = 0 with X ≠ 0).
  - The float64 copy is deep-copied after the hooks are installed and converted to double before moving to CPU.
  - The token-file hash is copied from metadata, not recomputed.
- **Verified in the installed transformers 5.21.0 source (cloud):** GPT-NeoX eager attention calls softmax with dtype float32 and casts back, and the rotary frequencies and cos/sin are built in float32. Our "float64 reference" was therefore not a full float64 reference.
- **Sources opened by us (abstract level only):**
  - Patrawala, Feng, Jones & Steinhardt, arXiv 2609.07876, "LLM Layers Immediately Correct Each Other": adjacent layers partly cancel each other's contributions (TLCM). It is present in 5 of 7 open model families, emerges in pretraining, and its correction scales with the preceding layer's output. **Prior work for the generic opposition we see to random rotations.**
  - Ahmad, Seth & Sankarapu, arXiv 2610.02173: signed dose axis, fixed counterweight coefficients, ablations as uncalibrated points on that axis. The final-normalization bounds are not in the abstract; NOT CHECKED in the full text.
  - Ferreira da Silva & Heimersheim, arXiv 2606.24964: activation plateaus; feature directions are less robust than mixtures of features; random and PCA controls give p ≈ 2.
- **Not checked by us:**
  - the page-level locations Reviewer A cites in Rushing & Nanda, McGrath et al. and Dahiya & Blondin;
  - the PLOS API and licence pages;
  - Reviewer A's evidence archive (`R30_evidence.zip`, not received) and its claim to have matched 1,269 analysis values;
  - its synthetic fixtures (malformed records reaching FAIL);
  - the softmax and rotary effect sizes on its tiny model.
- **Consequences:**
  - R30 v1 is not frozen.
  - The pilot verdict stays INCONCLUSIVE_GATE and is not to be reported as a registered negative.
  - Any v2 must implement a genuine float64 reference (float64 softmax and rotary), row-level storage, matched batch layouts and strict record loading before a new pilot.
  - Novelty of any "generic opposition" statement is limited by TLCM (2609.07876).
- **Decision pending (author):** implement R30 v2 as proposed and re-pilot, or stop R30 here.

## R30-review addendum — 2026-12-15 — Reviewer A evidence archive rerun by us (`review_a_r30/evidence/`)
- Archive `R30_evidence.zip`: SHA256SUMS all OK. We read both scripts in full before running them. They are read-only on the inputs, make no network calls and write no files.
- **`audit_r30.py`** (cloud, Python 3.13, NumPy 2.5.3, `python -I`, inputs = the ten files we sent): exit 0.
  - 1,269 analysis leaves reproduced, max discrepancy 8.9·10⁻¹⁵.
  - 56/56 diagnostics lines equal.
  - The competitor token changes on 57/128 cases between step10000 and step143000.
  - Output identical to Reviewer A's `audit.txt`, apart from version and timing lines. Saved as `audit_rerun.txt`.
- **`probe_r30.py`** (torch 2.15.0, transformers 5.21.0; runner hash b03eba4c… confirmed): exit 0.
  - Every synthetic line matches Reviewer A's `probe.txt`; the rotation-moment error is 7·10⁻¹⁵ vs their 2·10⁻¹⁴.
  - Confirmed on the current runner:
    - a duplicate final record appended last gives FAIL, and placed first gives INCONCLUSIVE_GATE;
    - malformed records (placeholder hashes, missing sensitivity rows, a single head, zero gradient energy) reach FAIL instead of a gate;
    - a planted pre-row difference of 0.25 gives d + r = 2.75 against an actual 3.00;
    - a zero w makes the rotation non-finite;
    - a sign-even response gives identical C and K at every dose;
    - double-precision softmax inputs return float32 in all four layers of the tiny model.
  - Saved as `probe_rerun.txt`.
- The "not checked" item for the archive in R30-review is now checked. The literature locations remain as recorded there.

## R30-stop — 2026-12-15 — R30 stopped by the author; project reassessment opened (`REASSESSMENT_2026-12-15.md`)
- Decision (Mohamed, 2026-12-15): option B. No R30 v2, no confirmatory run. The pilot stays INCONCLUSIVE_GATE and exploratory. It is not reported as a registered negative.
- Reason: after the verified Reviewer A review, the expected confirmatory outcome is FAIL. TLCM (2609.07876) covers the generic opposition, the mean-ablation protection rests on one head, and the engineering cost of v2 is high.
- Next: the author chooses between the options in the reassessment (write up, a new question within the topic, a new topic, or pause).

## PAPER-near-final — 2026-12-15 — Paper revised to a near-final draft (`paper/Relay_or_Counterweight_near_final_2026-12-15.pdf`, 31 pages)
- Built in a cloud CPU machine with pdflatex and bibtex: no undefined references, no errors.
- **Added:**
  - §3.4: opposition C vs protection K, with C = 2g/(1+q) and K = 2g − q.
  - §5.1: unit-selection sensitivity, with `tab_selection.tex` generated from `results/selection_reanalysis_*.json` and `round26_selection_check.json`. The no-noise relay baseline and the R26 independence requirement are withdrawn as general claims.
  - §6: R29 v5, with `tab_r29_arms.tex` and `tab_r29_rows.tex` generated from `results/round29v5.json` by `make_tables_r29v5.py`.
  - The R26 paragraph.
  - The failed R28 test in §10 (R28's κ renamed γ).
  - §9.4: the R30 pilot, marked unregistered and exploratory, with its gate failure.
  - Ledger rows H26.2–H29.4, giving 42 predictions, 16 failed.
- **Prior work added, each source opened by us:**
  - Pal et al. CVPR 2020, Lemma 10, read via fetch;
  - Helmbold & Long, COLT 2017;
  - Patrawala et al. 2609.07876;
  - Ferreira da Silva & Heimersheim 2606.24964;
  - Loshchilov & Hutter (AdamW).
- **Rewritten:** abstract, introduction findings, contributions, "What we do not claim", discussion and limitations.
- **Not done:**
  - figures for R29 (tables only);
  - a full read-through by the author;
  - checks of venue formatting and length.
