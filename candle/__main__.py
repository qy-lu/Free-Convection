"""Command line entry point. With no arguments, open the desktop workbench."""

import argparse
import json
import sys
from pathlib import Path

from .case import DEFAULT_OUTPUT, example, load_scene, prepare


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    p = argparse.ArgumentParser(prog="python -m candle", description=__doc__)
    sub = p.add_subparsers(dest="action")
    edit = sub.add_parser("edit", help="Open an editable scene")
    edit.add_argument("scene", type=Path, nargs="?")
    for name in ("prepare", "run"):
        run = sub.add_parser(name, help="Create a new run in a unique directory")
        run.add_argument("scene", type=Path, nargs="?")
        run.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
        run.add_argument("--duration", type=float)
        if name == "run":
            run.add_argument("--cpu", action="store_true")
    for name in ("view", "resume", "pause", "compare", "export", "movie"):
        cmd = sub.add_parser(name)
        cmd.add_argument("job", type=Path)
        if name == "resume":
            cmd.add_argument("--cpu", action="store_true")
            cmd.add_argument("--until", type=float)
        if name == "compare":
            cmd.add_argument("--csv", type=Path)
            cmd.add_argument("--ignition", type=float, default=6.4)
        if name == "movie":
            cmd.add_argument("file", type=Path, help="Silent MP4 with mesh, flow, and speed plot")
            cmd.add_argument("--fps", type=int, default=30)
            cmd.add_argument("--speed", type=float, default=1.0)
            cmd.add_argument("--start", type=float, default=0.0)
            cmd.add_argument("--end", type=float)
            cmd.add_argument("--cancel-file", type=Path, help=argparse.SUPPRESS)
            cmd.add_argument("--reference", action=argparse.BooleanOptionalAction, default=None)
        if name == "export":
            cmd.add_argument("file", type=Path, help="VTK fields (.vti), mesh (.stl/.vtp), or image (.png)")
            cmd.add_argument("--role", choices=["rotor", "fixed", "guide", "all"], default="all")
            cmd.add_argument("--frame", type=int, default=-1)
            cmd.add_argument(
                "--mode", choices=["slice", "volume", "iso", "arrows", "mesh"], default="volume"
            )
        if name in ("movie", "export"):
            cmd.add_argument(
                "--field", choices=["temperature", "rise", "speed", "vertical"], default="rise"
            )
    opts = p.parse_args()
    if opts.action in ("run", "prepare"):
        scene, assets = load_scene(opts.scene) if opts.scene else (example(), {})
        if opts.duration is not None:
            scene["run"]["duration_s"] = opts.duration
        job = prepare(scene, assets, opts.output)
        if opts.action == "prepare":
            print(job)
            return 0
        from .runner import run_job

        return run_job(job, cpu=opts.cpu)
    if opts.action == "pause":
        if not (opts.job / "job.json").is_file():
            p.error("Select a job folder")
        (opts.job / "pause.request").touch()
        return 0
    if opts.action == "resume":
        from .runner import run_job

        return run_job(opts.job, cpu=opts.cpu, resume=True, until=opts.until)
    if opts.action in ("compare", "export", "movie"):
        from .results import Result, compare, write_comparison

        result = Result(opts.job)
        if opts.action == "movie":
            from .movie import render

            render(
                result,
                opts.file,
                opts.field,
                speed=opts.speed,
                fps=opts.fps,
                start=opts.start,
                end=opts.end,
                show_reference=opts.reference,
                cancel_file=opts.cancel_file,
            )
        elif opts.action == "compare":
            metrics, rows = compare(result.rows, opts.ignition)
            print(json.dumps(metrics, indent=2))
            if opts.csv:
                write_comparison(opts.csv, rows)
        elif opts.file.suffix.lower() == ".vti":
            result.vtk(opts.frame).save(opts.file)
        elif opts.file.suffix.lower() in (".stl", ".vtp"):
            result.geometry(opts.frame, opts.role).save(opts.file)
        elif opts.file.suffix.lower() == ".png":
            from .viewer import screenshot

            screenshot(result, opts.frame, opts.file, opts.mode, opts.field)
        else:
            p.error("Expected a .vti, .vtp, .stl or .png path")
        return 0
    from .studio import main_window

    return main_window(getattr(opts, "scene", None), getattr(opts, "job", None))


if __name__ == "__main__":
    sys.exit(main())
