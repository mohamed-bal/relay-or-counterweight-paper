# Provenance of the result files

Every file in this folder was produced by a script in `frozen/` and is listed with its SHA-256 in `SHA256SUMS`. `rcpaper list` shows which script produces which file.

## Two raw files regenerated on 2026-12-15

The original raw run files of R14 and R16 were lost before the repository was assembled; only their aggregates (`round14_tfm_results.json`, `round16_results.json`) were kept. The two raw files below were regenerated on 2026-12-15 by running the frozen scripts unchanged (output path replaced in the work copy only), on a cloud CPU machine: Python 3.13.18, torch 2.15.0 (CPU), numpy 2.5.3.

| file | produced by | run time | check against the kept aggregate |
|---|---|---|---|
| `round14_tfm_runs.jsonl` | `round14_tfm.py` | 3394 s | `round14_analyse.py` on it gives `round14_tfm_results.json` bit-identical (231 values) |
| `round16_runs.jsonl` | `round16_sweep.py` | 1322 s | `round16_analyse.py` on it gives `round16_results.json` bit-identical (154 values) and `tab_r16.tex` byte-identical |

The aggregates contain every per-seed endpoint used in the paper, so the regenerated raw files carry the same numbers as the lost originals at the level the paper reports.

## One file from before R12

`round10_derivation_results.json` comes from an exploratory round before R12 whose script is not part of this package. It is included because three statements in the paper's prose rest on it: the second-order account of dropout misses the excess loss by 44% (prediction P0), and at dropout rates 0.3 and 0.4 the frozen damage fell to between 2·10⁻⁴ and 4·10⁻³ of the output variance while κ ranged from −18 to −0.6. `rcpaper claims` recomputes these numbers from the file; the file itself cannot be regenerated here.
