# Reproduction log

Each row below is a real run of `rcpaper run NAME --out build/rerun` followed by `rcpaper compare`. Frozen scripts were run unchanged; the R12, R13 and R15 entry scripts had their fixed output path replaced in the work copy only (see README).

## 2026-12-15, cloud CPU machine

Environment: Linux x86_64, Python 3.13.18, torch 2.15.0 (CPU), numpy 2.5.3, scipy 1.18.1, 2 threads.

Comparison rule: every numeric leaf must satisfy |stored − rerun| ≤ 1e-6 + 1e-4·max(|stored|, |rerun|); every boolean, string and verdict must be equal; the structure (keys, list lengths) must be equal. For R29 the wall-clock `seconds` and the `environment` block are excluded.

| experiment | output | leaves | failing | max abs diff | max rel diff | run time (s) |
|---|---|---|---|---|---|---|
| r12 | round12_confirm_results.json | 1112 | 0 | 1.07e-1 | 7.1e-6 | 74.5 |
| r13 | round13_mechanism_results.json | 851 | 0 | 8.9e-8 | 8.4e-6 | 179.8 |
| r15 | round15_denoise_results.json | 1505 | 0 | 3.6e-3 | 2.2e-5 | 66.1 |
| r23 | round23_shared.json | 752 | 0 | 0 | 0 | 167.0 |
| r25 | round25_sgd_noise.json | 219 | 0 | 0 | 0 | 130.9 |
| r26 | round26_unit_specific.json | 156 | 0 | 0 | 0 | 84.0 |
| r26sel | round26_selection_check.json | 200 | 0 | 0 | 0 | 85.9 |
| r28 | round28_fingerprint.json | 2208 | 0 | 0 | 0 | 86.5 |
| r28x | round28_explore_noise_subspace.json | 960 | 0 | 0 | 0 | 63.9 |
| r29 | round29v5.json | 33622 | 0 | 0 | 0 | 216.6 |
| sel13 | selection_reanalysis_r13.json | 180 | 0 | 0 | 0 | 127.3 |
| sel23 | selection_reanalysis_r23.json | 210 | 0 | 0 | 0 | 130.5 |
| sel25 | selection_reanalysis_r25.json | 180 | 0 | 1.7e-6 | 4.2e-6 | 131.3 |

All hypothesis verdicts in these files are identical to the stored ones.

The r12 maximum absolute difference (0.107) is on the entry `c_rr` of NONE, seed 4, unit 1, whose value is about 4.06·10⁵; its relative difference there is 2.6e-7.

## 2026-12-15, R14 and R16 (same machine)

The raw run files of R14 and R16 were missing; only aggregates were stored. Both experiments were re-run, then analysed with the frozen analysis scripts (`rcpaper post analyse_r14 analyse_r16 --inputs build/rerun/results`).

| experiment | run time (s) | analysis output vs stored aggregate |
|---|---|---|
| r14 (32 trainings) | 3394 | `round14_tfm_results.json`: 231 values, bit-identical |
| r16 (20 trainings) | 1322 | `round16_results.json`: 154 values, bit-identical; `tab_r16.tex` byte-identical |

The two regenerated raw files are now in `results/` (see `results/PROVENANCE.md`).

## Tables and figures (`rcpaper post`)

Every step reads only `results/` and the frozen analysis scripts.

| output | result |
|---|---|
| 16 of the 17 tables in `paper/tables` | byte-identical |
| `tab_ledger.tex` | written by hand; no script yet |
| fig1, fig2, fig3, fig5 | Linux: identical except the PDF creation date. Windows (author's machine, 2026-12-15): identical drawing commands; only the embedded font subsets differ |
| fig4 | plotted values bit-identical (they are stored in `round14_tfm_results.json`). The PDF page box depends on the platform's text metrics: on Linux it is 0.36 pt taller and 0.05 pt narrower than the stored one, on Windows 1.08 pt shorter and 2.35 pt narrower. Two runs on Linux gave the same file. |
| round17, round18, round18c summaries | numerically identical to the stored files |

`tab_r18_dose.tex` was stored with Windows line endings; it was converted to LF. The content is unchanged. On Windows the analysis scripts write Windows line endings; `rcpaper post` compares tables with line endings normalised and reports `identical (eol)`.

## 2026-12-15, R24 (same machine)

| experiment | output | leaves | failing | max abs diff | run time (s) |
|---|---|---|---|---|---|
| r24 (40 trainings) | round24_shared_tfm.jsonl | 3530 | 0 | 0 (bit-identical) | 3007 |

With R24, every CPU experiment of the paper has been re-run: 16 of 16 reproduce the stored results, 10 of them bit-identically.

## Not re-run

| experiment | reason |
|---|---|
| r17, r17diag, r18, r18c, r30 | GPU and Pythia checkpoints; raw files stored; every summary and table regenerates from them |

## Numbers in the prose (2026-12-15)

An audit extracted every decimal, fraction, percentage and power of ten from the paper's prose (`main.tex` and `sections/`, tables excluded): 263 tokens.

| outcome | tokens | what it means |
|---|---|---|
| the same string appears in a regenerated table | 225 | consistent with a table; a string match does not prove the sentence refers to that cell |
| equals, at the stated precision, a value in a result file | 21 | consistent with the results; same caveat |
| neither | 17 | each traced by hand, below |

The 17 tokens:

- 10 design or protocol constants, checked against the frozen code where they live there: doses 3% and 30% (`DOSES` in `round18_dose.py`), the learning rate 3·10⁻³ (three mentions), the IOI gate 75% and the tail gate 1% (`round17_pythia.py`), and the preregistered tolerance of 15% for P0.
- 1 number quoted from a cited paper (about 30% of direct-effect self-repair, Rushing and Nanda).
- 1 p-value written as 9·10⁻⁵ where the R23 table gives 9.1·10⁻⁵.
- 5 numbers computed after the fact, now recomputed from the result files by `rcpaper claims`: the R12 p-value, the 4% damage ratio of the R18c controls, the 77% energy share of one head in the R30 pilot, and the 44% miss and the 4·10⁻³ damage bound from the round before R12.

`rcpaper claims` checks eight groups of such statements (38 numbers in all, including the R18 slopes at the intermediate doses and every number of the R30 pilot paragraph). It also checks that the sentence still reads as it did, so an edit of the prose that changes a number makes the check fail. All eight pass, and the test suite runs the check.
