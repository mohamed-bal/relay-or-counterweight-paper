import pytest

from rcpaper.experiments import POST
from rcpaper.runner import run


@pytest.mark.slow
@pytest.mark.parametrize("step", list(POST.values()), ids=lambda e: e.name)
def test_post_step_reproduces_paper(layout, tmp_path, step):
    rec = run(layout, step, tmp_path)
    assert rec["status"] == "passed", (tmp_path / rec["log"]).read_text()[-2000:]
    for rel in step.artifacts:
        if rel.endswith(".tex"):
            made = (tmp_path / rel).read_bytes().replace(b"\r\n", b"\n")
            assert made == (layout.root / rel).read_bytes().replace(b"\r\n", b"\n"), rel
