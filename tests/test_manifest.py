import json

import pytest

from rcpaper import manifest
from rcpaper.cli import CHECKED


@pytest.mark.parametrize("folder", CHECKED)
def test_sums_match(layout, folder):
    c = manifest.check(layout.root / folder)
    assert c.ok, (c.missing, c.extra, c.changed)


def test_every_registry_hash_resolves(layout):
    reg = manifest.check_registry(layout.registry, *(layout.root / f for f in CHECKED), redaction=layout.redaction)
    assert reg.ok, (reg.unresolved, reg.stale)
    assert len(reg.resolved) >= 17


def test_redaction_map_matches_public_copies(layout):
    rows = json.loads(layout.redaction.read_text())
    assert rows
    for name, row in rows.items():
        assert manifest.sha256(layout.root / name) == row["published"], name
        assert row["original"] != row["published"], name


def test_stale_redaction_map_fails(tmp_path):
    (tmp_path / "registry").mkdir()
    (tmp_path / "frozen").mkdir()
    (tmp_path / "frozen" / "a.txt").write_text("new")
    old = "0" * 64
    (tmp_path / "registry" / "R.md").write_text(f"a.txt {old}\n")
    row = {"original": old, "published": "1" * 64}
    (tmp_path / "registry" / "REDACTION.json").write_text(json.dumps({"frozen/a.txt": row}))
    reg = manifest.check_registry(
        tmp_path / "registry" / "R.md", tmp_path / "frozen", redaction=tmp_path / "registry" / "REDACTION.json"
    )
    assert not reg.ok and reg.stale == ["frozen/a.txt"] and reg.unresolved == [old]


def test_r29_hash_table_matches_frozen_files(layout):
    table = json.loads((layout.protocols / "R29v5_hashes.json").read_text())
    for name, h in table.items():
        src = layout.frozen_file(name)
        assert manifest.sha256(src) == h, name


def test_tamper_is_detected(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    manifest.write(tmp_path)
    (tmp_path / "a.txt").write_text("y")
    (tmp_path / "b.txt").write_text("z")
    c = manifest.check(tmp_path)
    assert c.changed == ["a.txt"] and c.extra == ["b.txt"] and not c.ok


def test_malformed_sums_rejected(tmp_path):
    (tmp_path / manifest.SUMS).write_text("nothex  a.txt\n")
    with pytest.raises(ValueError):
        manifest.read(tmp_path)
