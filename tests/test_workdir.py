from rcpaper import manifest
from rcpaper.experiments import EXPERIMENTS, LEGACY_ROOT, POST, select
from rcpaper.workdir import prepare, untouched


def test_legacy_entry_is_patched_only_in_its_copy(layout, tmp_path):
    exp = EXPERIMENTS["r12"]
    work = tmp_path / "r12"
    sub = prepare(layout, exp, work, (layout.results,))
    assert sub is not None and sub.replacements == 2
    assert LEGACY_ROOT not in (work / exp.entry).read_text()
    assert sub.sha256_frozen == manifest.sha256(layout.frozen_file(exp.entry))
    assert LEGACY_ROOT in (layout.frozen_file(exp.entry)).read_text()
    assert untouched(layout, work, exp) == []


def test_imported_modules_stay_byte_identical(layout, tmp_path):
    exp = EXPERIMENTS["r13"]
    work = tmp_path / "r13"
    prepare(layout, exp, work, (layout.results,))
    assert manifest.sha256(work / "round12_confirm.py") == manifest.sha256(layout.experiments / "round12_confirm.py")


def test_modern_entry_is_not_patched(layout, tmp_path):
    exp = EXPERIMENTS["r29"]
    work = tmp_path / "r29"
    assert prepare(layout, exp, work, (layout.results,)) is None
    assert not (work / "SUBSTITUTION.json").exists()
    assert manifest.sha256(work / exp.entry) == manifest.sha256(layout.frozen_file(exp.entry))


def test_inputs_are_copied(layout, tmp_path):
    exp = EXPERIMENTS["r28"]
    work = tmp_path / "r28"
    prepare(layout, exp, work, (layout.results,))
    for name in exp.inputs:
        assert manifest.sha256(work / "results" / name) == manifest.sha256(layout.results / name)


def test_every_entry_exists_and_paper_cpu_outputs_are_declared(layout):
    for e in EXPERIMENTS.values():
        assert (layout.frozen_file(e.entry)).exists(), e.entry
        assert e.outputs, e.name
    assert {e.name for e in select(device="gpu")} == {"r17", "r17diag", "r18", "r18c", "r30"}


def test_post_steps_have_frozen_entries_and_outputs(layout):
    for e in POST.values():
        assert layout.frozen_file(e.entry).parent == layout.analysis, e.entry
        assert e.outputs or e.artifacts, e.name


def test_root_inputs_land_next_to_the_legacy_entry(layout, tmp_path):
    exp = POST["figures_mlp"]
    work = tmp_path / "fig"
    sub = prepare(layout, exp, work, (layout.results,))
    assert sub is not None
    for name in exp.inputs:
        assert (work / name).exists()


def test_legacy_outputs_are_declared_for_every_legacy_entry(layout):
    for e in [*EXPERIMENTS.values(), *POST.values()]:
        if LEGACY_ROOT in layout.frozen_file(e.entry).read_text(encoding="utf-8"):
            assert e.legacy or e.artifacts, e.name


def test_data_is_required_and_hash_checked(layout, tmp_path):
    import pytest

    exp = EXPERIMENTS["r30"]
    npy = layout.data / "r19_tokens.npy"
    if npy.exists():
        prepare(layout, exp, tmp_path / "r30", (layout.results,))
        assert (tmp_path / "r30" / "data" / "r19_tokens.npy").exists()
    else:
        with pytest.raises(FileNotFoundError):
            prepare(layout, exp, tmp_path / "r30", (layout.results,))
    prepare(layout, exp, tmp_path / "r30s", (layout.results,), with_data=False)
    assert not (tmp_path / "r30s" / "data").exists()
