# R29 v5 — Reader sharing and selection of path opposition (2026-12-14)

Status: frozen when its SHA-256 and the SHA-256 of `round29v5.py`, `round12_confirm.py` and `R29v5_hashes.json` are entered in `RESEARCH_REGISTRY_R17.md` (entry R29v5-freeze). Criteria do not change after that entry.

## 1. History and source
- v1–v3 (quantitative laws) were set aside after Reviewer B's reviews (registry R29-review, R29v2-review, R29v3-review).
- v4 (decay dose design) was reviewed by Reviewer A (`REVIEW_A_R29v4.md`). We reran all eight of its scripts (registry R29v4-review). The v4 draft is kept as `R29_protocol_v4_draft.md`.
- v5 implements the section "Revised design to freeze after review" of that review. Where the review leaves a detail open, the choice made here is listed in §9.

## 2. Claim under test
- Sharing one perturbation between the direct reader and the branch changes which splits of the total sensitivity are penalised. Initialisation and optimisation then select the split that is observed.
- Opposition between the paths (C) and output protection (K) are separate questions and are tested separately.
- The exact linear identity behind the design (derivation checked by us, registry R29v4-review): E L = (tᵀh + c − y)² + ((1+r)/2) Q_h(t) + ((1−r)/2) Q_h(z), with t = a + g, z = a − g, Q_h(v) = σ² Σ_i h_i² v_i².

## 3. Networks and training
- As R29 v4: teacher seed 7777 (`round12_confirm.make_teacher`), input 8, tanh h1 of width 16, 4,096 training points, batch 16, 3,200 updates, float32.
- Branch: B(h) = a2ᵀ f(W2 h + b2) + c2 with f linear or tanh. Direct path: a1ᵀh + c1.
- AdamW, lr 3e-3, betas (0.9, 0.999), eps 1e-8. Two parameter groups: W1 and b1 never decay; W2, b2, a1, c1, a2, c2 decay at the arm's rate (0 except arm W).
- Multiplicative noise on h1. SHARED: one draw h1(1 + σε) seen by both readers. INDEP: two successive draws from the same stream, ε₁ for the direct reader and ε₂ for the branch (the v4 stream, kept for reproduction).
- Penalties on the clean minibatch features h1, with autograd through the features and the branch gradient g(h) (g = W2ᵀa2 for linear; g = (f′(W2h + b2) ⊙ a2)ᵀW2 per example for tanh). Q₊ = σ² mean_batch Σ_i (h1_i (a1_i + g_i))², Q₋ the same with a1 − g, σ = 0.5. Added to the batch MSE.
- RNG: torch init 29000 + s, data 29100 + s, noise 29300 + s, held-out fit 29500 + s, evaluation 14300 + s, noisy held-out loss 91000 + s.
- **Confirmatory seeds: 20–29.** They have not been trained in any earlier round.

## 4. Arms (16)
| ID | Linear | Tanh | Training |
|---|---|---|---|
| N | yes | yes | clean |
| S | yes | yes | SHARED σ = 0.5 |
| I | yes | yes | INDEP σ = 0.5 |
| J | yes | — | INDEP σ = 0.5√2 (equal expected sum coefficient) |
| E | yes | — | SHARED σ = 0.5 after equalising the initial split: d0 = a1 − W2ᵀa2, W2 ← W2 + a2 d0ᵀ/(2‖a2‖²), a1 ← a1 − d0/2. Total t, c, W1, a2, b2 unchanged. |
| G | yes | yes | SHARED σ = 0.5 + Q₋ |
| U | yes | yes | SHARED σ = 0.5 + Q₊ |
| P | yes | — | clean + Q₊ |
| B | yes | — | clean + Q₊ + Q₋ |
| W | yes | yes | SHARED σ = 0.5, AdamW weight decay 1 on W2, b2, a1, c1, a2, c2 (descriptive only) |

S, E, G, U and W consume the identical shared noise stream. I and J consume the identical sequential stream (J scaled by its σ).

## 5. Readouts
Evaluation sets from rng 14300 + s: 4,000 selector points, 8,000 mean points, 8,000 evaluation points (drawn float32, used in float64). Ablation of unit i replaces h1_i by its mean μ_i. All 16 units are used; no unit is selected.
- d_i = a1_i(μ_i − h_i), r_i = B(h with h_i → μ_i) − B(h), per evaluation example.
- A = E Σ_i d_i², B₂ = E Σ_i r_i², X = E Σ_i d_i r_i.
- **C = −2X/(A + B₂)** (opposition; primary). Positive = opposition, negative = cooperation, |C| ≤ 1.
- **K = 1 − E Σ_i (d_i + r_i)²/A** (aggregate output protection).
- **T = E Σ_i h_i²(a1_i + g_i(h))²**, **D = E Σ_i h_i²(a1_i − g_i(h))²** (sensitivity energies of the sum and the difference).
- **S_weighted** = Σ_i F_i ρ_i / Σ_i F_i with frozen damage F_i = E[(a1_i(m_i − h_i))²] on the selector points (m = selector mean). Linear: ρ_i = sign(a1_i (W2ᵀa2)_i), set to 0 when |(W2ᵀa2)_i| < 10⁻³|a1_i| (identical to R12's c_rr < 10⁻⁶ rule; checked against the empirical correlation in the selftest). Tanh: ρ_i = R12 `coupling_stats` correlation of (d_i, r_i).
- Sign histogram (negative, zero, positive) and the frozen-damage share in the dead zone.
- Held-out fit: relative MSE on 8,000 points from rng 29500 + s.
- Noisy held-out loss: 16 paired draws (ε₁ then ε₂ per draw, rng 91000 + s, σ = 0.5). Matched = mean of the two matched squared errors (shared), crossed = mean of the two crossed ones (independent). The identity matched − crossed = (D₁ − D₂)(B₁ − B₂) is checked per point.
- Also: hidden energy E‖h‖², norms of a1, a2, W2, b2, ḡ, a1 + ḡ, a1 − ḡ, the intercepts, and for tanh the saturation share P(|f(W2h + b2)| > 0.9).
- Trajectory: all readouts at updates 0, 200, 800, 1600 and 3200 (update 0 is after equalisation in E). Only update 3200 enters a decision.

## 6. Gates
Run in the same process before any training; any failure gives INCONCLUSIVE_GATE on every row.
- Gate 0: R12 calibration.
- Selftest (`round29v5.py --selftest`), all of:
  - deterministic training; σ = 0 reduces S, I and J to N exactly; an unknown noise label is rejected;
  - noise replay: the data stream is common to all arms, the shared stream is identical in S, E, G, U and W and equals a fresh draw, the INDEP stream is sequential;
  - one-step decay on every tensor: W1 and b1 untouched; W2, b2, a1, c1, a2, c2 change by −lr·wd·p₀ (tolerance 10⁻⁶); decay groups match the specification in every arm;
  - equal split, float64 fixture: total kept, difference zero, product update g′ = g + d0/2, full output and every single-unit mean ablation unchanged (< 10⁻⁹); float32 actual initialisations: first-minibatch output change < 10⁻⁵;
  - branch gradient equals the autograd Jacobian; Q₊ and Q₋ match their definitions (float64, < 10⁻¹⁰);
  - planted controls through the real readout: relay twin (g = a1) gives C = −1, K = −3; antisymmetric fixed-total split gives C = +0.6 with all signs −1; r = −3d gives C = +0.6, K = −3; a silent branch (a2 = 0) is flagged PATH_COLLAPSE (linear and tanh);
  - linear dead-zone signs equal the empirical correlations on a trained network; the matched-minus-crossed identity holds on trained linear and tanh weights (< 10⁻⁹);
  - verdict fixtures: every row reaches SUPPORTED (10), INTERMEDIATE (7), NOT_SUPPORTED (5) and INCONCLUSIVE_GATE (one invalid record), and the sequence stops at the first non-SUPPORTED row; a path collapse blocks one seed visibly; a tie at the 0.10 margin fails; a zero comparator fails; fit labels;
  - schema validation rejects duplicate, missing and unexpected seeds, out-of-range values, wrong shapes and non-finite values; output JSON is strict (no NaN) and written atomically.
- `--run` refuses to start unless the SHA-256 of `R29_protocol.md`, `round29v5.py` and `round12_confirm.py` equal those in `R29v5_hashes.json`.
- Per record: all scalars finite; energies ≥ 0; |C| ≤ 1; final fit in [0, 0.1]; 16 finite ρ_i in [−1, 1] and 16 frozen damages ≥ 0; all five checkpoints present; identity error < 10⁻⁹; in E the float32 equal-split error < 10⁻⁵; decay groups as specified. Exactly one record per arm and seed. An arm with any failed record is invalid, and every row that uses it is INCONCLUSIVE_GATE.
- PATH_COLLAPSE: (A + B₂)/Var(y) ≤ 10⁻⁸ or min(A, B₂)/(A + B₂) ≤ 0.001, with Var(y) the teacher variance on the evaluation points. A collapsed (or undefined) record makes that seed fail the row; the seed is listed, never dropped.

## 7. Verdicts
- L(X, Y) := C_X − C_Y > 0.10 **and** C_Y < −0.10, in the same seed.
- All decision inputs, and the difference C_X − C_Y, are rounded to 12 decimals before comparison. Strict inequalities; a tie fails.
- Per row, count the seeds that satisfy the whole row: **9–10 SUPPORTED, 6–8 INTERMEDIATE, 0–5 NOT_SUPPORTED.**
- Rows are tested in this fixed order. Testing continues only after SUPPORTED. The first non-SUPPORTED row is the last confirmatory verdict; all later rows are printed and marked EXPLORATORY.

| Order | Question | Per-seed condition |
|---|---|---|
| H29.1 | Is linear sharing more oppositional? | L(S, I) ∧ L(S, J) |
| H29.2a | Is the expected linear penalty sufficient? | L(P, B) ∧ D_B < D_P/2 |
| H29.2b | Does the initial factor split matter? | L(S, E) ∧ D_E < D_S ∧ T_S > 0 ∧ \|T_E/T_S − 1\| ≤ 0.20 (linear) |
| H29.2c | Does extra difference pressure act selectively? | L(S, G) ∧ L(U, G) ∧ C_U > C_S − 0.10 ∧ D_G < D_S/2 (linear) |
| H29.2d | Does this transfer to tanh? | same as H29.2c in tanh |
| H29.3 | Does linear SHARED usually give a counterweight? | C_S > 0 ∧ S_weighted,S < 0 (linear) |
| H29.4 | Is there aggregate output protection? | K_S > 0 (linear); tanh K printed separately |

- **Fit qualification.** For each pair used by L in a row, a seed passes if |fit_X − fit_Y| ≤ 0.01. A SUPPORTED row is FIT_COMPARABLE only if at least 9 seeds pass the row and all its pair checks together; otherwise FIT_UNRESOLVED. FIT_UNRESOLVED is never evidence of an effect at preserved fit. All fit differences and failing seeds are reported.
- The stronger "fit held" mechanism claim requires H29.2a and H29.2b both SUPPORTED and FIT_COMPARABLE. H29.2c and H29.2d earn the label separately.
- The sequential rule bounds the chance of the first false confirmatory rejection: a true null with per-seed success probability ≤ 0.5 passes a row with probability ≤ 11/1024.

## 8. Descriptive outputs (no decisions)
- W against S: C, K, energies and fit per seed and in medians.
- tanh K_S, N arms, trajectories, noisy shared and independent loss and their contrast, sign histograms, norms, saturation, runtime.

## 9. Choices made here where the review leaves a detail open
1. Var(y) in the collapse gate is the teacher variance on the 8,000 evaluation points.
2. A collapsed or undefined record makes the seed fail the row and is listed; the arm is not invalidated.
3. The C difference in L is rounded to 12 decimals as well as its inputs.
4. Linear signs use the analytic dead-zone rule; tanh uses the R12 correlation.
5. Noisy-loss draws: ε₁ then ε₂ for each of the 16 draws from rng 91000 + s.
6. The E arm records its own float32 first-minibatch equal-split error per seed; a value ≥ 10⁻⁵ invalidates the record.
7. Pilot null replicates (§10) use noise base 39300; they are not part of the confirmatory run.

## 10. Design pilot (disclosed; outcomes seen; not confirmatory)
Run with `round29v5.py --pilot` (the 400–409 pilot ran the frozen `round29v5.py` byte for byte, same SHA-256; the 300–309 reproduction ran a version differing only by one `.detach()` call in the selftest), torch 2.15.0, NumPy 2.5.3, SciPy 1.18.1, one thread per process.
- **Reproduction of Reviewer A's E2 (seeds 300–309, already seen):** all 15 shared arms match Reviewer A's printed medians of S_weighted, C, K, T, D, hidden energy, A, B₂ and fit to 4 decimals (maximum difference 0.0000). Rows: H29.1–H29.2d 10/10 each (fit labels: COMPARABLE, COMPARABLE, COMPARABLE, UNRESOLVED 7/10, COMPARABLE); H29.3 7/10; H29.4 1/10.
- **Fresh pilot (seeds 400–409, never used before):** all records valid, no path collapse, maximum fit 0.043, identity error ≤ 4·10⁻¹⁶.
  - H29.1, H29.2a, H29.2b, H29.2d: 10/10, FIT_COMPARABLE. H29.2c: 10/10, FIT_UNRESOLVED (6/10 joint; fit fails in 404, 406, 408, 409).
  - H29.3: 5/10 (C_S > 0 in 7/10, S_weighted < 0 in 6/10). H29.4: 2/10. tanh K_S > 0: 2/10.
  - Medians of C: linear N −0.53, S +0.09, I −0.99, J −0.98, E −0.46, G −1.00, U +0.21, P +0.29, B −1.00, W −0.96; tanh N −0.28, S +0.59, I −0.31, G −0.28, U +0.64, W −0.65.
- **Null replicates (seeds 400–409):** the same arm trained on a second noise stream. L(S, S_rep) and L(S_rep, S), linear and tanh, and L(U, U_rep) both ways: 0/10 in each of the six directions (median |ΔC| 0.016–0.023). The sign of C_S agrees between replicates in 10/10 seeds, linear and tanh. Replacing S by S_rep in H29.1 still gives 10/10.
- **Reachability.** Every row reaches all four verdicts in the selftest fixtures. On real networks SUPPORTED, INTERMEDIATE (H29.3 on 300–309) and NOT_SUPPORTED (H29.3 on 400–409, H29.4) were all observed.
- **What a perfect mechanism and the null give.** In the linear B arm the objective's optimum has z = 0 on active coordinates, so C → −1 (observed −0.9997). A perfectly opposed split gives C > 0 with all signs negative (planted control). Under no manipulation (replicates) the L event did not fire in 60 comparisons.
- **Expectation stated before the run (inference).** H29.1–H29.2d are expected SUPPORTED; H29.2c is expected FIT_UNRESOLVED; H29.3 sits near the 5/6 boundary (5/10 and 7/10 in the two pilot blocks), so the sequence will probably stop there; H29.4 is expected NOT_SUPPORTED.

## 11. Interpretation rules (fixed before the run)
- If H29.1 passes and H29.2a fails, investigate gradient stochasticity.
- If H29.2b fails, the initialisation account is withdrawn.
- A SUPPORTED H29.2b means the initial split matters in this system; it does not show that training chooses opposition.
- H29.3 and H29.4 bound what the label "counterweight" can mean here: opposition (C) without protection (K) is reported as such, never as repair.
- A successful toy result is a claim about this training system and readout only. The Pythia checkpoint screen is a separate test.

## 12. Files
- `round29v5.py` (runner, selftest, analysis), `round12_confirm.py` (teacher, calibration, `coupling_stats`), `R29v5_hashes.json` (expected hashes), this protocol.
- Output: `results/round29v5.json`. Pilot outputs: `results/pilot_r29v5_400_409.json`, `results/repro_review_a_300_309.json`.
