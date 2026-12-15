# Environments

`lock-cpu.txt` pins every package of the environment in which the full check (`rcpaper hashes`, the test suite and `rcpaper post`) passed on 2026-12-15 on Windows 11 with Python 3.12. CI installs it on Linux with Python 3.12, taking torch from the CPU wheel index.

    python -m pip install -r requirements/lock-cpu.txt
    python -m pip install -e . --no-deps

The stored results were produced in these environments, as recorded in the result files and the registry:

| results | where | Python | torch | other |
|---|---|---|---|---|
| R12–R16 | cloud CPU machine | not recorded in the result files | not recorded | |
| R17, R18, R18c, R30 | Windows 11, AMD Radeon RX 7700 XT, ROCm 7.2.1 (HIP 7.2.53211), fp32, eager attention | 3.12.10 | 2.9.1+rocm7.2.1 | transformers 5.21.0, numpy 2.5.4 |
| R23–R28 | not recorded in the result files; the registry names the machine for some rounds | | | |
| R29 | cloud CPU machine (recorded in `round29v5.json`) | 3.13.18 | 2.15.0 | numpy 2.5.3, scipy 1.18.1 |

The re-runs of 2026-12-15 (Python 3.13.18, torch 2.15.0 CPU, numpy 2.5.3, Linux) reproduced the stored CPU results within the tolerances in `docs/REPRODUCTION.md`.
