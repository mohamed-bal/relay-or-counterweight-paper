# R14 — Transformer bridge protocol (frozen 2026-10-27, before the confirmatory runs)

Disclosure: one development run (seed 0, pre-LN, no dropout, 3000 steps) was used to time training and debug the instrument. It showed, for the top-4 heads, LayerNorm-mediated opposition (c_dr_ln about -0.73) and block-mediated relay (c_dr_blocks +0.36 to +0.83). Hypothesis T1 below is formed from that single run and is therefore tested only on fresh seeds; seed 0 is excluded.

## Model and task
3-layer pre-LN transformer, d_model 64, 4 heads, MLP 128, learned positions, vocab 32, sequence = 16 random tokens repeated once (induction task). Loss on the repeated half. Adam 1e-3, batch 64, 2000 steps. Accuracy on the repeated half reported per run.

## Instrument
Ablate one head (mean over an independent sample, per position). y = correct-token logit minus mean logit, over all predicted positions.
- y_frozen: all later writes (same-layer MLP and later layers) clamped to clean; final LayerNorm statistics frozen at clean.
- y_lnlive: same clamping, final LayerNorm recomputed.
- y_full: everything recomputed.
d = y_frozen - y_clean; r = y_full - y_frozen = r_LN + r_blocks with r_LN = y_lnlive - y_frozen and r_blocks = y_full - y_lnlive.
Reported per head: rho = corr(d, r), rho_blocks = corr(d, r_blocks), c_dr, c_dr_ln, c_dr_blocks (each E[d·]/E[d^2]).
Per seed: median over the top-4 heads of layers 0-1 by full-ablation damage on an independent selection batch.
Gate T0 (bookkeeping): for every measured head, a forward pass with the head replaced and all later writes clamped to clean reproduces y_lnlive to max abs error < 1e-3. If the gate fails, nothing is read.

## Arms (8 fresh seeds each, seeds 1-8)
- NONE: pre-LN, no dropout.
- DROPHEAD: whole-head dropout 0.2.
- RESDO: dropout 0.1 on attention and MLP residual writes.
- NOLN: no LayerNorm anywhere, no dropout.

## Hypotheses
- T1 (decomposition, formed on the dev run): in NONE, seed-median c_dr_ln < 0 in >= 7/8 seeds and c_dr_blocks > 0 in >= 7/8 seeds.
- T2 (noise-locus rule transfers to transformers): c_dr_blocks lower in DROPHEAD than NONE and lower in RESDO than NONE (Mann-Whitney one-sided, p < 0.05 each). Strong form: DROPHEAD c_dr_blocks < 0 in >= 6/8 seeds.
- T3 (no LayerNorm): NOLN rho > 0 in >= 7/8 seeds among runs reaching accuracy >= 0.9.
- Exploratory: trajectories of c_dr_ln and c_dr_blocks at steps 100, 250, 500, 1000, 2000.

All runs reported; no run excluded for its outcome; runs below accuracy 0.9 are flagged, not dropped.
