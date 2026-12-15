import pytest

from rcpaper.readme_figures import build


@pytest.mark.slow
def test_readme_assets_build(layout, tmp_path):
    made = build(layout, tmp_path / "figures")
    assert all(p.exists() and p.stat().st_size > 0 for p in made)
    ledger = (tmp_path / "LEDGER.md").read_text(encoding="utf-8")
    assert "42 predictions" in ledger and "16 failed" in ledger
