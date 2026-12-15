import os
from pathlib import Path

MARKER = "frozen"


def find_root(start: Path | None = None) -> Path:
    env = os.environ.get("RCPAPER_ROOT")
    if env:
        root = Path(env).resolve()
        if not (root / MARKER).is_dir():
            raise FileNotFoundError(f"RCPAPER_ROOT={env} has no {MARKER}/ folder")
        return root
    here = (start or Path.cwd()).resolve()
    for p in (here, *here.parents):
        if (p / MARKER).is_dir() and (p / "results").is_dir():
            return p
    pkg = Path(__file__).resolve().parents[2]
    if (pkg / MARKER).is_dir():
        return pkg
    raise FileNotFoundError("repository root not found; run inside the repository or set RCPAPER_ROOT")


class Layout:
    def __init__(self, root: Path | None = None):
        self.root = find_root() if root is None else Path(root).resolve()
        self.frozen = self.root / "frozen"
        self.experiments = self.frozen / "experiments"
        self.protocols = self.frozen / "protocols"
        self.analysis = self.frozen / "analysis"
        self.results = self.root / "results"
        self.registry = self.root / "registry" / "RESEARCH_REGISTRY.md"
        self.redaction = self.root / "registry" / "REDACTION.json"
        self.paper = self.root / "paper"
        self.build = self.root / "build"
        self.data = self.root / "data"

    @property
    def code_folders(self):
        return (self.experiments, self.analysis, self.protocols)

    def frozen_file(self, name: str):
        for folder in self.code_folders:
            if (folder / name).exists():
                return folder / name
        raise FileNotFoundError(name)
