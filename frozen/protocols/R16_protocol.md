# R16 — What produces learned counterweights without dropout? (frozen 2026-10-28, before any run)

Motivation. R14: in 3-layer no-dropout transformers on a single induction task the measured counterweight is entirely final-LayerNorm rescaling, and the blocks relay (8/8). In 7-9B instruct models renormalization explains at most 4.5% of recruitment (Ahmad et al. 2026), so their counterweights are learned. Something between the two settings creates learned counterweights. This protocol varies two candidates the small models lack: depth and task diversity.

Design. Same instrument and decomposition as R14 (block term c_dr_blocks and rho_blocks; LayerNorm term c_dr_ln). Heads from all layers except the last are eligible; top-4 by damage on an independent batch. No dropout anywhere. Pre-LN. 2000 Adam steps (lr 1e-3, batch 64). Five fresh seeds per cell (seeds 11-15).
- Cell S3: 3 layers, single task (induction repeat).
- Cell S6: 6 layers, single task.
- Cell M3: 3 layers, three-task mixture (repeat / reverse / shift-by-one, task token at position 0).
- Cell M6: 6 layers, three-task mixture.

Hypotheses.
- U1 depth: c_dr_blocks lower in S6 than S3 (Mann-Whitney one-sided p < 0.05).
- U2 diversity: c_dr_blocks lower in M3 than S3 (p < 0.05).
- U3 emergence: a cell in which c_dr_blocks < 0 in >= 4/5 seeds AND rho_blocks median < 0 (learned block-level counterweights without dropout).
- If none of U1-U3 holds, depth and task diversity at this scale are ruled out as the source, and the next candidates are width, data scale and training length.
Accuracy reported per run; runs below 0.9 flagged, not dropped.
