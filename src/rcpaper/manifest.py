import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

SUMS = "SHA256SUMS"
HEX = re.compile(r"\b[0-9a-f]{64}\b")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tracked(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.name != SUMS and "__pycache__" not in p.parts)


def compute(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): sha256(p) for p in tracked(folder)}


def write(folder: Path) -> Path:
    lines = [f"{h}  {name}" for name, h in sorted(compute(folder).items())]
    out = folder / SUMS
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out


def read(folder: Path) -> dict[str, str]:
    path = folder / SUMS
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `rcpaper hashes --write`")
    rows = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        h, sep, name = line.partition("  ")
        if not sep or not HEX.fullmatch(h):
            raise ValueError(f"{path}:{n}: malformed line")
        rows[name] = h
    return rows


@dataclass
class Check:
    folder: Path
    missing: list[str]
    extra: list[str]
    changed: list[str]

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.changed)


def check(folder: Path) -> Check:
    expected = read(folder)
    actual = compute(folder)
    return Check(
        folder=folder,
        missing=sorted(set(expected) - set(actual)),
        extra=sorted(set(actual) - set(expected)),
        changed=sorted(k for k in set(expected) & set(actual) if expected[k] != actual[k]),
    )


@dataclass
class RegistryCheck:
    resolved: dict[str, str]
    unresolved: list[str]
    pinned: list[str]
    via_map: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.unresolved or self.stale)


def read_redaction(path: Path | None, root: Path) -> tuple[dict[str, str], list[str]]:
    if path is None or not path.exists():
        return {}, []
    rows = json.loads(path.read_text(encoding="utf-8"))
    aliases = {}
    stale = []
    for name, row in rows.items():
        target = root / name
        if not target.exists() or sha256(target) != row["published"]:
            stale.append(name)
        aliases[row["original"]] = row["published"]
    return aliases, sorted(stale)


def check_registry(registry: Path, *folders: Path, redaction: Path | None = None) -> RegistryCheck:
    text = registry.read_text(encoding="utf-8")
    wanted = sorted(set(HEX.findall(text)))
    index = {}
    for folder in folders:
        for name, h in compute(folder).items():
            index.setdefault(h, f"{folder.name}/{name}")
    aliases, stale = read_redaction(redaction, registry.parent.parent)
    resolved = {}
    via_map = []
    unresolved = []
    for h in wanted:
        if h in index:
            resolved[h] = index[h]
        elif aliases.get(h) in index:
            resolved[h] = index[aliases[h]]
            via_map.append(h)
        else:
            unresolved.append(h)
    return RegistryCheck(
        resolved=resolved,
        unresolved=unresolved,
        pinned=sorted(set(resolved.values())),
        via_map=via_map,
        stale=stale,
    )
