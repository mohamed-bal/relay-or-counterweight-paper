# R13 — Mechanism protocol (frozen 2026-10-27, before any run)

Context. R12 confirmed (10/10 vs 10/10, p = 9.1e-5) that dropout on h1 flips the downstream coupling from relay (S > 0) to counterweight (S < 0) in small two-path nets, while label noise does not. Prior art found today: Hydra (McGrath et al. 2023) shows self-repair in Chinchilla-7B trained without dropout; a September 2026 blog study (Within Noise, "Trophic Cascades in a Transformer") reports that dropout raises self-repair about 1.7x in small GPT-2-style models but is not necessary, and that compensation in Pythia-410M is negative early in training and turns positive later. Therefore "dropout increases compensation" is NOT ours. The open question this protocol targets: what produces counterweights WITHOUT dropout.

## Instrument
Same as R12 (gate 0 re-run): per-seed S = mean corr(d, r) over top-4 h1 units, mean ablation, independent selection split. Trajectories: S at steps {0, 200, 400, 800, 1600, 3200}.

## Arms (MB 16, Adam 3e-3, 3200 steps, 10 seed-triples, no dropout unless stated)
- NONE: tanh h1.
- DO: dropout 0.2 on h1 (reference).
- MULT: multiplicative Gaussian noise on h1, h·(1 + 0.5ε) — same mean and variance as dropout 0.2, no deletion.
- ADD: additive Gaussian noise on h1, σ = 0.3.
- INPUT: input noise x + 0.5ε, clean targets.
- H2DO: dropout 0.2 on h2 only.
- RELU: ReLU h1 (endogenous absence ~ half of inputs).
- RELU-L1: ReLU h1 + activation L1 penalty 1e-3 (more endogenous absence).

## Hypotheses
- H3 (deletion vs moments): MULT S < 0 in >= 8/10 -> second-moment perturbation suffices; MULT not different from NONE (p >= 0.05) -> deletion structure is specific.
- H4 (locus): H2DO not different from NONE (p >= 0.05), i.e. noise must hit the variable being ablated.
- H5 (endogenous-absence bridge): RELU-L1 median S < NONE median S with Mann-Whitney p < 0.01, AND per-seed active fraction correlates positively with S across the RELU and RELU-L1 arms (Spearman rho > 0, p < 0.05).
- Exploratory: ADD, INPUT reported without decision rule; trajectories reported for all arms.

## Outcome handling
All arms reported. Clean performance on clean labels reported per arm. No arm excluded for its result.
