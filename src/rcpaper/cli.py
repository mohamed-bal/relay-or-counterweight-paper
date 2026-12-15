import argparse
import json
import re
import sys
import zlib
from pathlib import Path

from . import manifest
from .compare import compare
from .experiments import EXPERIMENTS, POST, select
from .manifest import sha256
from .paths import Layout
from .runner import run

CHECKED = ("frozen/experiments", "frozen/analysis", "frozen/protocols", "results")
DATA_DIR = "data"


def cmd_hashes(layout: Layout, a: argparse.Namespace) -> int:
    folders = [layout.root / f for f in CHECKED]
    if a.write:
        for f in folders:
            print(f"wrote {manifest.write(f).relative_to(layout.root)}")
        return 0
    ok = True
    for f in folders:
        c = manifest.check(f)
        status = "ok" if c.ok else "FAIL"
        print(f"{status:4} {f.relative_to(layout.root)}: {len(manifest.read(f))} files")
        for kind in ("missing", "extra", "changed"):
            for name in getattr(c, kind):
                print(f"     {kind}: {name}")
        ok &= c.ok
    data = manifest.read(layout.data)
    present = {n: manifest.sha256(layout.data / n) for n in data if (layout.data / n).exists()}
    bad_data = sorted(n for n, h in present.items() if h != data[n])
    absent = sorted(set(data) - set(present))
    print(
        f"{'ok' if not bad_data else 'FAIL':4} data: {len(present)} of {len(data)} files present"
        + (f" (absent: {', '.join(absent)})" if absent else "")
    )
    for n in bad_data:
        print(f"     changed: {n}")
    ok &= not bad_data
    reg = manifest.check_registry(layout.registry, *folders, redaction=layout.redaction)
    print(
        f"{'ok' if reg.ok else 'FAIL':4} registry: {len(reg.resolved)} SHA-256 values resolve to files"
        f" ({len(reg.via_map)} through registry/REDACTION.json)"
    )
    for h in reg.unresolved:
        print(f"     unresolved: {h}")
    for name in reg.stale:
        print(f"     REDACTION.json out of date: {name}")
    return 0 if ok and reg.ok else 1


def cmd_list(layout: Layout, a: argparse.Namespace) -> int:
    for e in EXPERIMENTS.values():
        print(f"{e.name:8} {e.round:5} {e.device:4} {e.entry:34} -> {', '.join(e.outputs)}")
    for e in POST.values():
        made = [*e.outputs, *(x.rsplit("/", 1)[-1] for x in e.artifacts)]
        print(f"{e.name:13} {e.round:7} post {e.entry:24} -> {', '.join(made)}")
    return 0


def cmd_run(layout: Layout, a: argparse.Namespace) -> int:
    exps = select(a.names or None, None if a.names else a.device)
    out = Path(a.out) if a.out else layout.build / ("smoke" if a.smoke else "rerun")
    search = tuple(Path(p) for p in a.inputs)
    failed = 0
    for e in exps:
        print(f"[{e.name}] {'smoke' if a.smoke else 'full'} ...", flush=True)
        rec = run(layout, e, out, smoke=a.smoke, search=search)
        print(f"[{e.name}] {rec['status']} {rec.get('seconds', '')}s", flush=True)
        failed += rec["status"] == "failed"
    summary = out / "runs" / "summary.json"
    summary.parent.mkdir(parents=True, exist_ok=True)
    rows = {p.stem: json.loads(p.read_text()) for p in sorted(summary.parent.glob("*.json")) if p.name != summary.name}
    summary.write_text(
        json.dumps({k: {"status": v["status"], "seconds": v.get("seconds")} for k, v in rows.items()}, indent=1),
        encoding="utf-8",
    )
    return 1 if failed else 0


def cmd_compare(layout: Layout, a: argparse.Namespace) -> int:
    rerun = Path(a.rerun) / "results"
    aliases, _ = manifest.read_redaction(layout.redaction, layout.root)
    rows = []
    bad = 0
    for e in select(a.names or None, None):
        for name in e.outputs:
            stored, new = layout.results / name, rerun / name
            if not new.exists():
                continue
            if not stored.exists():
                rows.append({"experiment": e.name, "file": name, "status": "no stored file"})
                continue
            d = compare(stored, new, ignore=e.volatile, aliases=aliases)
            ok = d.within(a.atol, a.rtol)
            bad += not ok
            rows.append(
                {
                    "experiment": e.name,
                    "file": name,
                    "status": "match" if ok else "DIFFERS",
                    "leaves": d.leaves,
                    "max_abs": d.max_abs,
                    "max_rel": d.max_rel,
                    "worst": d.worst,
                    "failing_leaves": d.failing(a.atol, a.rtol),
                    "ignored_keys": list(e.volatile),
                    "mismatches": d.mismatches[:20],
                }
            )
    for r in rows:
        extra = f"leaves {r['leaves']} max_abs {r['max_abs']:.3g} max_rel {r['max_rel']:.3g}" if "leaves" in r else ""
        print(f"{r['status']:14} {r['experiment']:7} {r['file']:38} {extra}")
        for m in r.get("mismatches", [])[:5]:
            print(f"               {m}")
    (Path(a.rerun) / "compare.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 1 if bad else 0


PDF_STREAM = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.S)
FONT_MAGIC = (b"\x00\x01\x00\x00", b"OTTO", b"true")


def pdf_drawing(path: Path) -> list[bytes]:
    out = []
    for m in PDF_STREAM.finditer(path.read_bytes()):
        try:
            data = zlib.decompress(m.group(1))
        except zlib.error:
            data = m.group(1)
        if data[:4] not in FONT_MAGIC:
            out.append(data)
    return out


def pdf_status(made: Path, paper: Path) -> str:
    strip = re.compile(rb"/(CreationDate|ModDate) \(D:[^)]*\)")
    if strip.sub(b"", made.read_bytes()) == strip.sub(b"", paper.read_bytes()):
        return "identical (dates)"
    if pdf_drawing(made) == pdf_drawing(paper):
        return "identical drawing"
    return "pdf layout differs"


def cmd_post(layout: Layout, a: argparse.Namespace) -> int:
    out = Path(a.out)
    search = tuple(Path(p) for p in a.inputs)
    names = a.names or list(POST)
    unknown = [n for n in names if n not in POST]
    if unknown:
        print(f"unknown post step(s): {', '.join(unknown)}")
        return 2
    report = []
    bad = 0
    for name in names:
        e = POST[name]
        rec = run(layout, e, out, search=search)
        print(f"[{e.name}] {rec['status']} {rec['seconds']}s", flush=True)
        if rec["status"] != "passed":
            bad += 1
            report.append({"step": e.name, "file": None, "status": "STEP FAILED"})
            continue
        for rel in e.artifacts:
            made, paper = out / rel, layout.root / rel
            if rel.endswith(".png"):
                status = "made"
            elif not paper.exists():
                status = "not in paper"
            elif made.read_bytes() == paper.read_bytes():
                status = "identical"
            elif made.read_bytes().replace(b"\r\n", b"\n") == paper.read_bytes().replace(b"\r\n", b"\n"):
                status = "identical (eol)"
            elif rel.endswith(".pdf"):
                status = pdf_status(made, paper)
            else:
                status = "DIFFERS"
                bad += 1
            report.append({"step": e.name, "file": rel, "status": status})
        for name_out in e.outputs:
            stored = layout.results / name_out
            made = out / "results" / name_out
            if stored.exists():
                d = compare(stored, made, ignore=e.volatile)
                ok = d.within(a.atol, a.rtol)
                bad += not ok
                report.append(
                    {
                        "step": e.name,
                        "file": f"results/{name_out}",
                        "status": "match" if ok else "DIFFERS",
                        "max_rel": d.max_rel,
                        "mismatches": d.mismatches[:10],
                    }
                )
            else:
                report.append({"step": e.name, "file": f"results/{name_out}", "status": "made", "sha256": sha256(made)})
    for r in report:
        print(f"  {r['status']:16} {r['step']:13} {r['file']}")
    (out / "post_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 1 if bad else 0


def cmd_claims(layout: Layout, a: argparse.Namespace) -> int:
    from .claims import check

    bad = 0
    for r in check(layout):
        status = "ok" if r.ok else ("TEXT CHANGED" if not r.found else "MISMATCH")
        bad += not r.ok
        print(f"{status:12} {r.claim.name:28} {r.claim.tex:22} computed: {r.value}")
        if not r.ok:
            print(f"{'':12} expected: {r.claim.expected}")
    return 1 if bad else 0


def cmd_readme(layout: Layout, a: argparse.Namespace) -> int:
    from .readme_figures import build

    for path in build(layout, Path(a.out) if a.out else None):
        print(f"wrote {path.relative_to(layout.root) if path.is_relative_to(layout.root) else path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rcpaper")
    ap.add_argument("--root", default=None, help="repository root (default: auto-detect)")
    sp = ap.add_subparsers(dest="cmd", required=True)
    h = sp.add_parser("hashes", help="check or write SHA256SUMS and cross-check the registry")
    h.add_argument("--write", action="store_true")
    h.set_defaults(fn=cmd_hashes)
    ls = sp.add_parser("list", help="list experiments")
    ls.set_defaults(fn=cmd_list)
    r = sp.add_parser("run", help="run frozen experiments in isolated work folders")
    r.add_argument("names", nargs="*")
    r.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--out", default=None)
    r.add_argument("--inputs", action="append", default=[], help="extra folder searched for inputs before results/")
    r.set_defaults(fn=cmd_run)
    po = sp.add_parser("post", help="regenerate tables, figures and summaries and compare them with the paper")
    po.add_argument("names", nargs="*")
    po.add_argument("--out", default="build/post")
    po.add_argument("--inputs", action="append", default=[], help="extra folder searched for inputs before results/")
    po.add_argument("--atol", type=float, default=1e-6)
    po.add_argument("--rtol", type=float, default=1e-4)
    po.set_defaults(fn=cmd_post)
    cl = sp.add_parser("claims", help="recompute numbers stated in the paper's prose from results/")
    cl.set_defaults(fn=cmd_claims)
    rf = sp.add_parser("readme", help="draw the README figures and write docs/LEDGER.md")
    rf.add_argument("--out", default=None)
    rf.set_defaults(fn=cmd_readme)
    c = sp.add_parser("compare", help="compare re-run results with stored results")
    c.add_argument("names", nargs="*")
    c.add_argument("--rerun", default="build/rerun")
    c.add_argument("--atol", type=float, default=1e-6)
    c.add_argument("--rtol", type=float, default=1e-4)
    c.set_defaults(fn=cmd_compare)
    a = ap.parse_args(argv)
    layout = Layout(Path(a.root) if a.root else None)
    return a.fn(layout, a)


if __name__ == "__main__":
    sys.exit(main())
