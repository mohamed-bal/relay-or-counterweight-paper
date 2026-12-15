import json
import math
from dataclasses import dataclass, field
from pathlib import Path


def load(path: Path):
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class Diff:
    leaves: int = 0
    max_abs: float = 0.0
    max_rel: float = 0.0
    worst: str = ""
    mismatches: list[str] = field(default_factory=list)
    errors: list[tuple[float, float]] = field(default_factory=list)

    def failing(self, atol: float, rtol: float) -> int:
        return sum(err > atol + rtol * scale for err, scale in self.errors)

    def within(self, atol: float, rtol: float) -> bool:
        return not self.mismatches and self.failing(atol, rtol) == 0


def _walk(a, b, path: str, d: Diff, ignore: frozenset[str], aliases: dict[str, str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in ignore:
                continue
            if k not in a or k not in b:
                d.mismatches.append(f"{path}/{k}: key only in {'stored' if k in a else 'rerun'}")
                continue
            _walk(a[k], b[k], f"{path}/{k}", d, ignore, aliases)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            d.mismatches.append(f"{path}: length {len(a)} vs {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _walk(x, y, f"{path}[{i}]", d, ignore, aliases)
        return
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        d.leaves += 1
        if aliases.get(a, a) != b:
            d.mismatches.append(f"{path}: {a!r} vs {b!r}")
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        d.leaves += 1
        if math.isnan(a) and math.isnan(b):
            return
        err = abs(a - b)
        scale = max(abs(a), abs(b))
        d.errors.append((err, scale))
        rel = err / max(scale, 1e-300)
        if err > d.max_abs:
            d.max_abs, d.worst = err, path
        d.max_rel = max(d.max_rel, rel if err else 0.0)
        return
    d.mismatches.append(f"{path}: type {type(a).__name__} vs {type(b).__name__}")


def compare(stored: Path, rerun: Path, ignore: tuple[str, ...] = (), aliases: dict[str, str] | None = None) -> Diff:
    d = Diff()
    _walk(load(stored), load(rerun), "", d, frozenset(ignore), aliases or {})
    return d
