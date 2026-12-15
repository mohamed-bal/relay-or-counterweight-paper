from dataclasses import dataclass, field

LEGACY_ROOT = "/home/user/genesis"


@dataclass(frozen=True)
class Experiment:
    name: str
    round: str
    entry: str
    args: tuple[str, ...] = ()
    device: str = "cpu"
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    legacy: tuple[str, ...] = ()
    smoke: tuple[str, ...] | None = None
    paper: tuple[str, ...] = field(default_factory=tuple)
    volatile: tuple[str, ...] = ()
    root_inputs: bool = False
    artifacts: tuple[str, ...] = ()
    kind: str = "run"
    data: tuple[str, ...] = ()


def _smoke_import(module: str, expr: str) -> tuple[str, ...]:
    return ("-c", f"import {module} as m, sys; ok = {expr}; print('smoke', ok); sys.exit(0 if ok else 1)")


def _smoke_compile(entry: str, *imports: str) -> tuple[str, ...]:
    code = (
        f"import sys; compile(open({entry!r}, encoding='utf-8').read(), {entry!r}, 'exec'); "
        + "".join(f"import {m}; " for m in imports)
        + "print('smoke', True)"
    )
    return ("-c", code)


EXPERIMENTS: dict[str, Experiment] = {
    e.name: e
    for e in (
        Experiment(
            "r12",
            "R12",
            "round12_confirm.py",
            outputs=("round12_confirm_results.json",),
            legacy=("round12_confirm_results.json",),
            smoke=_smoke_import("round12_confirm", "m.calibration()[1]"),
            paper=("tab_r12", "tab_cal", "fig1_instrument", "fig2_noise_locus"),
        ),
        Experiment(
            "r13",
            "R13",
            "round13_mechanism.py",
            outputs=("round13_mechanism_results.json",),
            legacy=("round13_mechanism_results.json",),
            smoke=_smoke_import("round13_mechanism", "len(m.ARMS) == 8"),
            paper=("tab_r13", "fig3_trajectories"),
        ),
        Experiment(
            "r14",
            "R14",
            "round14_tfm.py",
            outputs=("round14_tfm_runs.jsonl",),
            legacy=("round14_tfm_runs.jsonl",),
            smoke=_smoke_import("round14_tfm", "len(m.ARMS) > 0"),
            paper=("tab_r14", "fig4_transformer_decomposition", "fig5_transformer_trajectories"),
        ),
        Experiment(
            "r15",
            "R15",
            "round15_denoise.py",
            outputs=("round15_denoise_results.json",),
            legacy=("round15_denoise_results.json",),
            smoke=_smoke_import("round15_denoise", "m.STEPS == 3200"),
            paper=("tab_r15",),
        ),
        Experiment(
            "r16",
            "R16",
            "round16_sweep.py",
            outputs=("round16_runs.jsonl",),
            legacy=("round16_runs.jsonl",),
            smoke=_smoke_import("round16_sweep", "len(m.CELLS) > 0"),
            paper=("tab_r16",),
        ),
        Experiment(
            "r23",
            "R23",
            "round23_shared.py",
            outputs=("round23_shared.json",),
            smoke=("--selftest",),
            paper=("tab_r23",),
        ),
        Experiment(
            "r24",
            "R24",
            "round24_shared_tfm.py",
            outputs=("round24_shared_tfm.jsonl",),
            smoke=("--selftest",),
            paper=("tab_r24",),
        ),
        Experiment("r25", "R25", "round25_sgd_noise.py", outputs=("round25_sgd_noise.json",), smoke=("--selftest",)),
        Experiment(
            "r26",
            "R26",
            "round26_unit_specific.py",
            outputs=("round26_unit_specific.json",),
            smoke=("--selftest",),
        ),
        Experiment(
            "r26sel",
            "R26",
            "round26_selection_check.py",
            outputs=("round26_selection_check.json",),
            smoke=_smoke_compile(
                "round26_selection_check.py", "round12_confirm", "round13_mechanism", "round26_unit_specific"
            ),
            paper=("tab_selection",),
        ),
        Experiment(
            "r28",
            "R28",
            "round28_fingerprint.py",
            inputs=("round26_unit_specific.json",),
            outputs=("round28_fingerprint.json",),
            smoke=("--selftest",),
        ),
        Experiment(
            "r28x",
            "R28",
            "round28_explore_noise_subspace.py",
            outputs=("round28_explore_noise_subspace.json",),
            smoke=_smoke_compile("round28_explore_noise_subspace.py", "round28_fingerprint", "round26_unit_specific"),
        ),
        Experiment(
            "r29",
            "R29",
            "round29v5.py",
            args=("--run",),
            outputs=("round29v5.json",),
            smoke=("--selftest",),
            paper=("tab_r29_arms", "tab_r29_rows", "tab_selection"),
            volatile=("seconds", "environment"),
        ),
        Experiment(
            "sel13",
            "R26",
            "selection_reanalysis.py",
            args=("r13",),
            outputs=("selection_reanalysis_r13.json",),
            smoke=_smoke_compile("selection_reanalysis.py", "round13_mechanism", "round23_shared", "round25_sgd_noise"),
            paper=("tab_selection",),
        ),
        Experiment(
            "sel23",
            "R26",
            "selection_reanalysis.py",
            args=("r23",),
            outputs=("selection_reanalysis_r23.json",),
            paper=("tab_selection",),
        ),
        Experiment(
            "sel25",
            "R26",
            "selection_reanalysis.py",
            args=("r25",),
            outputs=("selection_reanalysis_r25.json",),
            paper=("tab_selection",),
        ),
        Experiment(
            "r17",
            "R17",
            "round17_pythia.py",
            args=("--tier", "A", "--tier", "B", "--purge-cache"),
            device="gpu",
            outputs=("round17_pythia_v2.jsonl",),
            smoke=("--selftest",),
            paper=("tab_r17_size", "tab_r17_time"),
        ),
        Experiment(
            "r17diag",
            "R17",
            "round17_diag_induction.py",
            device="gpu",
            outputs=("round17_diag_induction.json",),
        ),
        Experiment(
            "r18",
            "R18",
            "round18_dose.py",
            args=("--tier", "A", "--tier", "B", "--isolate", "--purge-cache"),
            device="gpu",
            outputs=("round18_dose.jsonl",),
            smoke=("--selftest",),
            paper=("tab_r18_dose",),
        ),
        Experiment(
            "r18c",
            "R18c",
            "round18c_specific.py",
            args=("--tier", "A", "--tier", "B", "--isolate", "--purge-cache"),
            device="gpu",
            outputs=("round18c_specific.jsonl",),
            smoke=("--selftest",),
            paper=("tab_r18c", "tab_r18c_time"),
        ),
        Experiment(
            "r30",
            "R30",
            "round30_screen.py",
            args=("--block", "pilot"),
            device="gpu",
            outputs=("round30_screen_pilot.jsonl",),
            data=("r19_tokens.npy", "r19_tokens.json"),
            smoke=("--selftest",),
        ),
    )
}


def _post(name, rnd, entry, inputs, outputs=(), artifacts=(), args=(), legacy=(), root_inputs=False, volatile=()):
    return Experiment(
        name,
        rnd,
        entry,
        args=args,
        inputs=inputs,
        outputs=outputs,
        artifacts=artifacts,
        legacy=legacy,
        root_inputs=root_inputs,
        volatile=volatile,
        kind="post",
    )


def _tables(*names: str) -> tuple[str, ...]:
    return tuple(f"paper/tables/{n}.tex" for n in names)


def _figures(*names: str) -> tuple[str, ...]:
    return tuple(f"paper/figures/{n}.{ext}" for n in names for ext in ("pdf", "png"))


POST: dict[str, Experiment] = {
    e.name: e
    for e in (
        _post(
            "tables_mlp",
            "R12-R15",
            "make_tables.py",
            inputs=(
                "round12_confirm_results.json",
                "round13_mechanism_results.json",
                "round14_tfm_runs.jsonl",
                "round15_denoise_results.json",
            ),
            root_inputs=True,
            artifacts=_tables("tab_r12", "tab_r13", "tab_r14", "tab_r15", "tab_cal"),
        ),
        _post(
            "figures_mlp",
            "R12-R13",
            "make_figures.py",
            inputs=("round12_confirm_results.json", "round13_mechanism_results.json"),
            root_inputs=True,
            artifacts=_figures("fig1_instrument", "fig2_noise_locus", "fig3_trajectories"),
        ),
        _post(
            "analyse_r14",
            "R14",
            "round14_analyse.py",
            inputs=("round14_tfm_runs.jsonl",),
            root_inputs=True,
            outputs=("round14_tfm_results.json",),
            legacy=("round14_tfm_results.json",),
            artifacts=_figures("fig4_transformer_decomposition", "fig5_transformer_trajectories"),
        ),
        _post(
            "analyse_r16",
            "R16",
            "round16_analyse.py",
            inputs=("round16_runs.jsonl",),
            root_inputs=True,
            outputs=("round16_results.json",),
            legacy=("round16_results.json",),
            artifacts=_tables("tab_r16"),
        ),
        _post(
            "analyse_r17",
            "R17",
            "round17_analyse.py",
            inputs=("round17_pythia_v2.jsonl",),
            outputs=("round17_summary.json",),
            artifacts=_tables("tab_r17_size", "tab_r17_time"),
        ),
        _post(
            "analyse_r18",
            "R18",
            "round18_analyse.py",
            inputs=("round18_dose.jsonl", "round17_pythia_v2.jsonl"),
            outputs=("round18_summary.json",),
            artifacts=_tables("tab_r18_dose"),
        ),
        _post(
            "analyse_r18c",
            "R18c",
            "round18c_analyse.py",
            args=("--out", "results/round18c_summary_rerun.json"),
            inputs=("round18c_specific.jsonl", "round18_dose.jsonl"),
            outputs=("round18c_summary_rerun.json",),
        ),
        _post(
            "tables_r18c",
            "R18c",
            "make_tables_r18c.py",
            inputs=("round18c_summary_rerun.json",),
            artifacts=_tables("tab_r18c", "tab_r18c_time"),
        ),
        _post("tables_r23", "R23", "make_tables_r23.py", inputs=("round23_shared.json",), artifacts=_tables("tab_r23")),
        _post(
            "tables_r24",
            "R24",
            "make_tables_r24.py",
            inputs=("round24_shared_tfm.jsonl",),
            artifacts=_tables("tab_r24"),
        ),
        _post(
            "tables_r29",
            "R29",
            "make_tables_r29v5.py",
            inputs=(
                "round29v5.json",
                "round26_selection_check.json",
                "selection_reanalysis_r13.json",
                "selection_reanalysis_r23.json",
                "selection_reanalysis_r25.json",
            ),
            artifacts=_tables("tab_r29_arms", "tab_r29_rows", "tab_selection"),
        ),
    )
}


def select(names: list[str] | None = None, device: str | None = None) -> list[Experiment]:
    if names:
        unknown = [n for n in names if n not in EXPERIMENTS]
        if unknown:
            raise KeyError(f"unknown experiment(s): {', '.join(unknown)}; known: {', '.join(EXPERIMENTS)}")
        chosen = [EXPERIMENTS[n] for n in names]
    else:
        chosen = list(EXPERIMENTS.values())
    return [e for e in chosen if device is None or e.device == device]
