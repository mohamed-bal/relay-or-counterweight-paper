import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .experiments import Experiment
from .manifest import sha256
from .paths import Layout
from .workdir import prepare, untouched


def environment() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine()}
    for mod in ("numpy", "scipy", "torch", "transformers"):
        try:
            info[mod] = __import__(mod).__version__
        except ImportError:
            info[mod] = None
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["torch_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    return info


def run(layout: Layout, exp: Experiment, out: Path, smoke: bool = False, search: tuple[Path, ...] = ()) -> dict:
    if smoke and exp.smoke is None:
        return {"experiment": exp.name, "mode": "smoke", "status": "skipped", "reason": "no smoke command"}
    out = out.resolve()
    work = out / "work" / exp.name
    sub = prepare(layout, exp, work, (*search, layout.results), with_data=not smoke)
    inputs_used = {n: sha256((work if exp.root_inputs else work / "results") / n) for n in exp.inputs}
    drift = untouched(layout, work, exp)
    if drift:
        raise RuntimeError(f"{exp.name}: copies differ from frozen/: {drift}")
    if smoke:
        args = list(exp.smoke) if exp.smoke[0] == "-c" else [exp.entry, *exp.smoke]
    else:
        args = [exp.entry, *exp.args]
    cmd = [sys.executable, *args]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", DISABLE_SAFETENSORS_CONVERSION="1")
    (out / "logs").mkdir(parents=True, exist_ok=True)
    log = out / "logs" / f"{exp.name}{'.smoke' if smoke else ''}.log"
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        fh.write("$ " + " ".join(cmd) + "\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=work, env=env, stdout=fh, stderr=subprocess.STDOUT)
    seconds = round(time.time() - t0, 1)
    record = {
        "experiment": exp.name,
        "round": exp.round,
        "mode": "smoke" if smoke else "full",
        "command": cmd[1:],
        "started_utc": started,
        "seconds": seconds,
        "returncode": proc.returncode,
        "status": "passed" if proc.returncode == 0 else "failed",
        "log": log.relative_to(out).as_posix(),
        "substitution": asdict(sub) if sub else None,
        "entry_sha256_frozen": sha256(layout.frozen_file(exp.entry)),
        "inputs": inputs_used,
        "environment": environment(),
        "outputs": {},
    }
    if not smoke and proc.returncode == 0:
        (out / "results").mkdir(exist_ok=True)
        for name in exp.legacy:
            src = work / name
            if src.exists():
                shutil.move(str(src), work / "results" / name)
        for name in exp.outputs:
            src = work / "results" / name
            if not src.exists():
                record["status"] = "failed"
                record["outputs"][name] = None
                continue
            shutil.copy2(src, out / "results" / name)
            record["outputs"][name] = sha256(src)
        for rel in exp.artifacts:
            src = work / rel
            if not src.exists():
                record["status"] = "failed"
                record["outputs"][rel] = None
                continue
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            record["outputs"][rel] = sha256(src)
    (out / "runs").mkdir(exist_ok=True)
    (out / "runs" / f"{exp.name}{'.smoke' if smoke else ''}.json").write_text(
        json.dumps(record, indent=1), encoding="utf-8"
    )
    return record
