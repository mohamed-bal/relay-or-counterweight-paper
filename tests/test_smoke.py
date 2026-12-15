import pytest

from rcpaper.experiments import select
from rcpaper.runner import run


@pytest.mark.slow
@pytest.mark.parametrize("exp", [e for e in select(device="cpu") if e.smoke], ids=lambda e: e.name)
def test_cpu_smoke(layout, tmp_path, exp):
    rec = run(layout, exp, tmp_path, smoke=True)
    assert rec["status"] == "passed", (tmp_path / rec["log"]).read_text()[-2000:]
