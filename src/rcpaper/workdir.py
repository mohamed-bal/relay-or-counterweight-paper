import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

from . import manifest
from .experiments import LEGACY_ROOT, Experiment
from .manifest import sha256
from .paths import Layout


@dataclass
class Substitution:
    file: str
    legacy_root: str
    target: str
    replacements: int
    sha256_frozen: str
    sha256_patched: str


def find_input(name: str, search: tuple[Path, ...]) -> Path:
    for folder in search:
        if (folder / name).exists():
            return folder / name
    raise FileNotFoundError(f"input {name} not found in {', '.join(str(f) for f in search)}")


def prepare(
    layout: Layout, exp: Experiment, work: Path, search: tuple[Path, ...], with_data: bool = True
) -> Substitution | None:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for folder in layout.code_folders:
        for src in sorted(folder.iterdir()):
            if src.is_file() and src.name != "SHA256SUMS":
                shutil.copy2(src, work / src.name)
    for sub in ("results", "paper/tables", "paper/figures"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    if exp.data and with_data:
        expected = manifest.read(layout.data)
        (work / "data").mkdir()
        for name in exp.data:
            src = layout.data / name
            if not src.exists():
                raise FileNotFoundError(f"{exp.name}: {src} is missing; see data/README.md")
            if manifest.sha256(src) != expected.get(name):
                raise ValueError(f"{exp.name}: {src} does not match data/SHA256SUMS")
            shutil.copy2(src, work / "data" / name)
    for name in exp.inputs:
        shutil.copy2(find_input(name, search), (work if exp.root_inputs else work / "results") / name)
    entry = work / exp.entry
    text = entry.read_text(encoding="utf-8")
    count = text.count(LEGACY_ROOT)
    if count == 0:
        return None
    frozen_sha = sha256(entry)
    entry.write_text(text.replace(LEGACY_ROOT, work.resolve().as_posix()), encoding="utf-8", newline="")
    sub = Substitution(
        file=exp.entry,
        legacy_root=LEGACY_ROOT,
        target=work.resolve().as_posix(),
        replacements=count,
        sha256_frozen=frozen_sha,
        sha256_patched=sha256(entry),
    )
    (work / "SUBSTITUTION.json").write_text(json.dumps(asdict(sub), indent=1), encoding="utf-8")
    return sub


def untouched(layout: Layout, work: Path, exp: Experiment) -> list[str]:
    changed = []
    for folder in layout.code_folders:
        for src in sorted(folder.iterdir()):
            if not src.is_file() or src.name in ("SHA256SUMS", exp.entry):
                continue
            if sha256(src) != sha256(work / src.name):
                changed.append(src.name)
    return changed
