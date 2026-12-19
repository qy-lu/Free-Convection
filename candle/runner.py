"""Local Julia worker control, shared between the Qt front end and the CLI."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from .case import ROOT, check_space, load_scene
from .results import last_time, target_time


def julia_executable():
    configured = os.environ.get("CANDLE_JULIA")
    if configured:
        return configured
    if os.name == "nt":
        # juliaup's WindowsApps alias may be inaccessible to a GUI subprocess.
        binaries = list((Path.home() / ".julia/juliaup").glob("julia-1.12.*/bin/julia.exe"))
        if binaries:
            return str(max(binaries, key=lambda f: f.stat().st_mtime))
    result = shutil.which("julia")
    if not result:
        raise FileNotFoundError("找不到 Julia，请设置 CANDLE_JULIA 指向 julia.exe")
    return result


def command(path, *, resume=False, cpu=False, until=None):
    if resume:
        scene, _ = load_scene(path)
        goal = target_time(path, scene["run"]["duration_s"]) if until is None else float(until)
        if not 0 < goal <= 1e6:
            raise ValueError("结束时间需在 0 到 1,000,000 秒之间")
        # Existing frame files after the checkpoint will be replaced in place.
        check_space(path, scene, remaining=max(0.0, goal - last_time(path)))
    args = [
        julia_executable(),
        f"--project={ROOT}",
        "--startup-file=no",
        str(ROOT / "examples/run_candle.jl"),
        str(Path(path).resolve()),
    ]
    if resume:
        args.append("--resume")
    if cpu:
        args.append("--cpu")
    if until is not None:
        args.extend(["--until", str(float(until))])
    return args


def run_job(path, **options):
    path = Path(path)
    args = command(path, **options)
    print(path, flush=True)
    if options.get("resume"):
        (path / "pause.request").unlink(missing_ok=True)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    with (path / "compute.log").open("a", encoding="utf-8") as log:
        with subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=flags,
            start_new_session=os.name != "nt",
        ) as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
            except KeyboardInterrupt:
                (path / "pause.request").touch()
                print("Waiting for a safe checkpoint ...", flush=True)
                for line in process.stdout:
                    log.write(line)
            return process.wait()
