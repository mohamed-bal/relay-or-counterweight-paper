# R24 — Shared versus split DropHead in small transformers (frozen 2026-12-14, before any confirmatory run)

## Question
In two-path networks (R23), dropout reversed the coupling only when one draw reached both the direct path and the downstream path. Independent draws left a relay in every seed.

In R14, DropHead lowered the block coupling c_dr_blocks of small transformers (median +0.04 against +0.29, one-sided p = 0.003). In standard DropHead the masked head output enters the residual stream once. Every later reader therefore sees the same draw: the final readout (the direct path of the ablation) and every later sublayer (the downstream path).

This round asks whether the DropHead effect on the blocks also needs that sharing.

## Model, task and instrument (as R14)
- 3-layer pre-LN transformer, d_model 64, 4 heads, MLP 128, learned positions, vocabulary 32.
- Induction task: 16 random tokens repeated once, loss on the repeated half.
- Adam 1e-3, batch 64, 2000 steps. Training uses `forward_masked`, which builds each reader's input from the stored writes. Without masks it equals `Model.forward` (selftest).
- Measurement: `tfm_lab.score_heads`, unchanged.
  - The top-4 heads of layers 0–1 are chosen by full-ablation damage on a selection batch; mean ablation with means from an independent batch; evaluation on 512 further sequences.
  - Per head: rho, rho_blocks, c_dr, c_dr_ln, c_dr_blocks.
  - Per seed: the median over the four heads.
- Gate T0 (bookkeeping error < 1e-3 for every measured head) as in R14.

## Arms (10 fresh seeds each, seeds 101–110; RNG bases 24000, 24100, 24200, 24300)
Readers of the head outputs of layer l are: the MLP of layer l, the attention and MLP of every later layer, and the final readout. Each mask is Bernoulli(0.8) per sequence and head, scaled by 1/0.8.

| Arm | Masks for the head outputs of each layer |
|---|---|
| NONE | none |
| DH_SHARED | one mask seen by every reader (= R14 DROPHEAD; selftest checks equality) |
| DH_SPLIT | one mask for the final readout, an independent mask shared by all later sublayers (the R23 split) |
| DH_INDEP | an independent mask for every reader |

## Primary endpoint
The seed-level c_dr_blocks: the measure that DropHead moved in R14. rho_blocks, total rho and c_dr_ln are secondary and reported without decision rules.

## Gates
- **T0.** Bookkeeping error below 1e-3. If it fails, nothing is read.
- **Replication.** DH_SHARED c_dr_blocks lower than NONE, one-sided Mann–Whitney p < 0.05. If it fails, H24.1 and H24.2 are INCONCLUSIVE_GATE.

## Hypotheses (one-sided Mann–Whitney on the 10 seed values per arm)
- **H24.1 (direct versus downstream).** Compare DH_SHARED with DH_SPLIT:
  - SHARING_MATTERS if DH_SHARED < DH_SPLIT with p < 0.05;
  - SHARING_NOT_NEEDED if DH_SHARED vs DH_SPLIT has two-sided p ≥ 0.05 and DH_SPLIT < NONE with one-sided p < 0.05;
  - INTERMEDIATE otherwise.
- **H24.2 (every reader independent).** The same rule with DH_INDEP in place of DH_SPLIT.

Our prediction, from R23 and the first-order cross-term argument, is SHARING_MATTERS for both.

## Outcome handling
- Every run is reported, and no run is excluded for its outcome. Runs below accuracy 0.9 are flagged, not dropped.
- Trajectories at steps 100, 250, 500, 1000 and 2000 are reported for every arm.
- The protocol, script and lab SHA-256 are written into the first line of the results file and into the registry before the run.
- One timing run (DH_INDEP, seed 999, 200 steps, outside the confirmatory seeds) was made before freezing: about 12 s per 200 steps. Its values are not used.

## Deviations
(none yet)
