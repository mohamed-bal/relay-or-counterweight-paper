# R28 — Peer-reference fingerprint in networks whose training cause is known (frozen 2026-12-14, before any confirmatory run)

## Purpose
R27 on Pythia needs a statistic that can tell a reader that opposes a unit's deviation from what its peers predict (a peer-reference or denoising reader) from a reader that opposes the unit itself (blanket suppression). Before using such a statistic on Pythia, R28 checks it on the 40 R26 networks, where the training cause of each counterweight is known.

In the R26 networks, h1 = tanh(W1 x + b1) is a function of an 8-dimensional input, so its 16 units lie on an 8-dimensional manifold. Independent multiplicative noise (IND) pushes h1 off that manifold in every direction. A downstream path trained under it can lower the loss by correcting off-manifold deviations, which is denoising. Ablating one unit is an off-manifold move, so denoising shows up as a counterweight. Blanket suppression would show up the same way. R28 separates them.

## Networks
- The R26 networks, retrained with `round26_unit_specific.train` (same seeds, arms NONE, IND, LOWRANK, FULLCOR, s = 0..9).
- Retraining was checked before this freeze: the cloud rerun of R26 reproduces every S in `results/round26_unit_specific.json` exactly (maximum |ΔS| = 0).
- Units: the top-4 h1 units by ablation damage, chosen exactly as for S (`round13_mechanism.measure`, index 300 + seed). The selftest checks that S recomputed by R28 equals `measure`.

## Measurements (first order, float64, exact gradients)
- New data per seed from RNG 28000 + s: a fit split (8,000) and an evaluation split (8,000).
- g(h) = ∂B/∂h1, the per-example gradient of the downstream path B = a2ᵀ tanh(W2 h1 + b2). Direct effect of a change δh: a1ᵀδh.
- For each unit i, fit L by least squares with intercept on the fit split: h1_i from the 15 peers u. R² is reported on the evaluation split.
- On the evaluation split, with δu = u − ū (natural peer deviation) and δm = Lᵀδu:
  - **own** edit: δh = δm on unit i only; direct effect d_P = a1_i δm;
  - **peer** edit: δh = δu on the peers only;
  - **joint** edit: both (a move along the fitted peer map).
- Gains are least-squares slopes with intercept.
  - b_own = slope of the own response on d_P.
  - b_joint = slope of the joint response on its own direct effect, d_P + a1_{−i}ᵀδu.
  - Reviewer A's form, all on d_P: own_P, peer_P, joint_P; and ker_P, a peer edit with the component along L removed and its norm restored.
- **Q per unit** = (b_joint − b_own) / |b_own|, defined only when b_own < 0. Blanket suppression gives 0. A reader that ignores natural co-movement gives 1. Q per network = median over its units with b_own < 0.
- **D per network** = median over the top-4 units of b_joint − b_own.
- **Exact-manifold reference.** At each example, the tangent space of the manifold is the column space of J = diag(1 − h1²) W1. With P_T its projector and P_N = I − P_T:
  - κ_N = −Σ a1ᵀ P_N g / Σ a1ᵀ P_N a1;
  - κ_T the same with P_T;
  - C = κ_N − κ_T.
  - A denoiser opposes the direct path off the manifold only (C > 0). Blanket suppression opposes it equally on both (C = 0).

## Design pilot (disclosed; no trained network's gains were computed)
- Seed 999, outside the confirmatory set: L fits the top units with evaluation R² of 0.89–1.00 (NONE) and 0.999–1.00 (IND).
- Planted readers on the seed-999 IND network's own h1 and a1, not trained:
  - BLANKET (g = −0.7 a1): Q = 0, C = 0;
  - perfect DENOISE (g = −0.7 P_N a1): unit Q = 0.59, 0.73, 0.87, 0.63, C = 0.7.
  - The L move is not exactly tangent, so even a perfect denoiser gives Q below 1. The threshold Q ≥ 0.3 was set from these planted values.
- **Same pilot, Reviewer A's peer gain.** Under the perfect DENOISE reader, peer_P was −0.10, +0.20, +0.43, −0.21, and joint_P was −0.27 to −0.57. When every unit is denoised, the peers' own corrections enter the peer response, so peer_P does not detect a whole-layer denoiser here. This is recorded before the run as a finding about the statistic (H28.4).

## Gates
- **Gate 0:** the R12 calibration.
- **Gate 1 (selftest):** the planted readers give exact values (|error| < 1e-6):
  - BLANKET: b_own = b_joint = −0.7, κ_N = κ_T = 0.7;
  - RELAY: all +0.7, κ = −0.7;
  - ANCHOR (target-only reference reader): own −0.7, peer_P +0.7, joint 0, Q = 1;
  - DENOISE: κ_N = 0.7, κ_T = 0.
  - Also: the finite-difference gradient error < 1e-6; the tangent projector is idempotent and spans J; S reproduces `measure`.
- **Replication gate:** every retrained S equals the R26 file (|ΔS| < 1e-9).
- **Fit gate:** median over IND networks of the median top-4 evaluation R² ≥ 0.5.
- If a gate fails, H28.1–H28.4 are INCONCLUSIVE_GATE.

## Hypotheses (counts out of the 10 IND networks; SUPPORTED if ≥ 8, NOT_SUPPORTED if ≤ 5, INTERMEDIATE otherwise)
- **H28.1 (L-proxy fingerprint):** Q ≥ 0.3. Prediction: SUPPORTED.
- **H28.2 (exact manifold):** C > 0. Prediction: SUPPORTED.
- **H28.3 (validity of the proxy):** over all 40 networks, Spearman(D, C):
  - SUPPORTED if ρ ≥ 0.5 and p < 0.01;
  - NOT_SUPPORTED if ρ < 0.2 or p ≥ 0.05;
  - INTERMEDIATE otherwise.
  - Prediction: SUPPORTED.
- **H28.4 (Reviewer A's peer gain):** peer_P > 0. Prediction from the pilot: not reliable; we expect NOT_SUPPORTED or INTERMEDIATE.

## Reading of outcomes
- H28.1 and H28.2 SUPPORTED: IND counterweights are denoising, and the L-based Q detects it. R27 v2 on Pythia should use Q (own versus joint), not peer_P.
- H28.2 SUPPORTED but H28.1 not: the L proxy fails even where the truth is known. Redesign before Pythia.
- H28.2 NOT_SUPPORTED: IND counterweights are not off-manifold denoising, and the peer-reference account of counterweights loses its basis in the toy.
- Other arms are reported descriptively. Most of their units are relays (b_own > 0, Q undefined), so an arm contrast on Q would mostly restate S.

## Limits
- First order only.
- Without held-out noise, a fixed network cannot show why training produced its reader (Reviewer A point 3). The training cause here comes from R26's randomized arms.
- The downstream path also carries signal along the manifold. A positive b_joint can come from signal sharing, and that also raises Q. C has the same property on the tangent side. This is why H28.1 and H28.2 are paired with H28.3.

## Reporting
- Every network and unit is reported. No exclusions.
- The SHA-256 of the protocol, the script and the R26 results file is written into the results file and the registry before the run.

## Deviations
(none yet)
