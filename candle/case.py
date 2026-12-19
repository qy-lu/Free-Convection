"""Validate and freeze editable scenes into self-contained simulation jobs."""

import copy
import datetime as dt
import json
import os
import re
import shutil
import uuid
import zipfile
from pathlib import Path

import numpy as np

from .geometry import Part, build_parts, markers

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path(
    os.environ.get(
        "CANDLE_OUTPUT", "E:/Computation/Free-Convection" if Path("E:/").is_dir() else ROOT / "out/candle"
    )
)
FACES = ("open", "wall", "slip", "inlet")
MAX_SCENE_BYTES = 512 * 1024**2


def example():
    return json.loads((ROOT / "examples/candle.json").read_text(encoding="utf-8"))


def dump_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def profile_rows(source):
    """Time, power factor, displacement (mm), radial and vertical width factors."""
    for row in source["profile"]:
        if len(row) not in (5, 7):
            raise ValueError("每个时间点需包含时间、功率倍率、三轴偏移，可附加径向和竖向宽度倍率")
        yield [*row, 1.0, 1.0] if len(row) == 5 else row


def validate(scene, assets):
    if scene["format"] != 1:
        raise ValueError("不支持的场景版本")
    json.dumps(scene, allow_nan=False)
    if not isinstance(scene["name"], str) or not scene["name"].strip():
        raise ValueError("请为场景命名")

    def check(x, lo, hi, label, integer=False):
        if type(x) not in (float, int) or not lo <= x <= hi or (integer and type(x) is not int):
            raise ValueError(f"{label} 范围为 {lo} – {hi}")
        return x

    def vector(vec, lo, hi, label):
        if len(vec) != 3:
            raise ValueError(f"{label} 需要 3 个分量")
        for v in vec:
            check(v, lo, hi, label)
        return np.asarray(vec)

    n = scene["grid"]["cells"]
    if len(n) != 3 or any(type(i) is not int or not 16 <= i <= 1024 or i % 8 for i in n):
        raise ValueError("三个方向的网格数均需为 8 的倍数，范围 16 – 1024")
    if np.prod(n) > 96_000_000:
        raise ValueError("当前网格过大，请减少网格数")
    h = check(scene["grid"]["spacing_mm"], 0.1, 20, "网格间距")
    extent = np.array(n) * h
    air, r, run = scene["air"], scene["rotor"], scene["run"]
    if not all(type(v) is bool for v in (scene["stand"], r["builtin"], r["locked"], r["pendants"])):
        raise ValueError("转盘和支架的开关需要布尔值")
    check(air["ambient_c"], -100, 300, "环境温度")
    check(air["rho"], 0.01, 100, "空气密度")
    check(air["cp"], 10, 10000, "比热")
    for key in ["nu", "alpha"]:
        check(air[key], 1e-8, 1e-2, "扩散系数")
    check(air["gravity"], 0, 100, "重力加速度")
    if len(scene["boundaries"]) != 6:
        raise ValueError("请设置六个面的边界条件")
    kinds = []
    for face in scene["boundaries"]:
        kind = face["type"]
        if kind not in FACES:
            raise ValueError("未知的边界类型")
        kinds.append(kind)
        if kind == "inlet":
            check(face["speed"], 0, 10, "入口速度")
        if face.get("temperature_c") is not None:
            check(face["temperature_c"], -100, 1500, "边界温度")
    if "inlet" in kinds and "open" not in kinds:
        raise ValueError("有进气口时至少保留一个开放面")
    vector(r["pivot_mm"], -10000, 10000, "转轴位置")
    check(r["blades"], 2, 64, "叶片数", True)
    check(r["radius_mm"], 5, 1000, "转盘半径")
    check(r["pitch_deg"], -85, 85, "叶片倾角")
    check(r["skin"], 0, 1, "切向耦合")
    check(r["grip"], 0.01, 20, "法向耦合系数")
    check(r["inertia_g_cm2"], 0.01, 1e8, "转动惯量")
    for key in ("dry_uNm", "viscous_uNms", "drag_uNms2"):
        check(r[key], 0, 1e6, "摩擦系数")
    check(r["initial_deg"], -3600, 3600, "初始角度")
    check(r["initial_rpm"], -2000, 2000, "初始转速")
    if len(scene["sources"]) > 64:
        raise ValueError("单个场景最多支持 64 个热源")
    for source in scene["sources"]:
        if not isinstance(source["name"], str) or not source["name"].strip():
            raise ValueError("请为热源命名")
        position = vector(source["position_mm"], -10000, 10000, "热源中心")
        widths = vector(source["sigma_mm"], h * 0.35, 1000, "热源宽度 σ")
        check(source["power_w"], 0, 10000, "热源功率")
        lo = extent * [-0.5, -0.5, 0]
        prev = -1
        if not 1 <= len(source["profile"]) <= 512:
            raise ValueError("每个热源需要 1 – 512 个时间点")
        for t, factor, x, y, z, radial, axial in profile_rows(source):
            check(t, 0, 1e7, "时间")
            check(factor, 0, 100, "热源倍率")
            if t <= prev:
                raise ValueError("热源时间必须严格递增")
            point = position + vector([x, y, z], -10000, 10000, "热源偏移")
            check(radial, 0.01, 100, "径向宽度倍率")
            check(axial, 0.01, 100, "竖向宽度倍率")
            if np.min(widths * [radial, radial, axial]) < h * 0.35:
                raise ValueError(f"热源 {source['name']} 在 {t:g} 秒时宽度过小，请加密网格或增加 σ")
            if (point < lo).any() or (point > lo + extent).any():
                raise ValueError(f"热源 {source['name']} 在 {t:g} 秒时超出计算域")
            prev = t
    ids = set()
    for mesh in scene["meshes"]:
        name = mesh["id"]
        if (
            not isinstance(mesh["name"], str)
            or not mesh["name"].strip()
            or type(mesh["center"]) is not bool
        ):
            raise ValueError("请检查模型名称和居中选项")
        if (
            not re.fullmatch("[A-Za-z0-9_-]{1,64}", name)
            or name not in assets
            or name in ids
            or name in ("stand", "rotor")
        ):
            raise ValueError("模型数据缺失或重复")
        ids.add(name)
        tri = assets[name]
        if (
            tri.ndim != 3
            or tri.shape[1:] != (3, 3)
            or not 0 < len(tri) <= 2_000_000
            or not np.isfinite(tri).all()
        ):
            raise ValueError("模型坐标无效")
        if mesh["role"] not in ("rotor", "fixed", "guide"):
            raise ValueError("模型需指定为转动体、固定体或参考模型")
        if not re.fullmatch("#[0-9a-fA-F]{6}", mesh["color"]):
            raise ValueError("无效的模型颜色")
        vector(mesh["position_mm"], -10000, 10000, "模型位置")
        vector(mesh["rotation_deg"], -3600, 3600, "模型角度")
        check(mesh["scale"], 1e-6, 1e6, "模型缩放")
        check(mesh["skin"], 0, 1, "切向耦合")
    check(run["duration_s"], 0.001, 1e6, "模拟时间")
    check(run["frame_s"], 0.001, 60, "输出间隔")
    check(run["checkpoint_s"], 0.01, 3600, "存档间隔")
    check(run["stride"], 1, 16, "抽样间隔", True)
    check(run["dt_max_ms"], 0.001, 5, "最大时间步")
    check(run["cfl"], 0.03, 0.48, "CFL")
    check(run["cycles"], 1, 8, "压力 V 循环次数", True)
    return scene


def estimated_bytes(scene, duration=None):
    """Conservative storage budget, including a checkpoint being published."""
    n = np.array(scene["grid"]["cells"])
    run = scene["run"]
    if duration is None:
        duration = run["duration_s"]
    cells = np.prod(n)
    stride = run["stride"]
    stored = np.prod((n + stride - 1) // stride)
    frames = 1 + np.ceil(duration / run["frame_s"])
    # Every restart is paired with a viewable snapshot, including saves
    # that do not coincide with a regular output time.
    ratio = run["checkpoint_s"] / run["frame_s"]
    if abs(ratio - round(ratio)) > 1e-10:
        frames += np.floor(duration / run["checkpoint_s"])
    checkpoint = 4 * (4 * np.prod(n + 4) + cells)
    return int(frames * (8 * stored + 512) + 3 * checkpoint)


def check_space(output, scene, *, remaining=None, extra=0):
    needed = estimated_bytes(scene, remaining) + 128 * 1024**2 + extra
    free = shutil.disk_usage(output).free
    if free < needed:
        raise OSError(
            f"预计还需要 {needed / 1024**3:.2f} GiB，可用 {free / 1024**3:.2f} GiB。"
            "请释放磁盘空间，或新建任务并增大输出间隔或抽样间隔。"
        )


def solver_input(scene):
    """A narrow, numeric TOML interface. Celsius/mm and µN m become SI here."""
    air, rotor, run = scene["air"], scene["rotor"], scene["run"]
    values = {
        "version": 1,
        "n": scene["grid"]["cells"],
        "h": scene["grid"]["spacing_mm"] * 1e-3,
        "air": [air["nu"], air["alpha"], air["ambient_c"] + 273.15, air["rho"], air["cp"], air["gravity"]],
        "pivot": [x * 1e-3 for x in rotor["pivot_mm"]],
        "inertia": rotor["inertia_g_cm2"] * 1e-7,
        "dry": rotor["dry_uNm"] * 1e-6,
        "viscous": rotor["viscous_uNms"] * 1e-6,
        "drag": rotor["drag_uNms2"] * 1e-6,
        "grip": rotor["grip"],
        "locked": rotor["locked"],
        "angle": float(np.deg2rad(rotor["initial_deg"])),
        "omega": rotor["initial_rpm"] * np.pi / 30,
        "dt_max": run["dt_max_ms"] * 1e-3,
        **{k: run[k] for k in ("duration_s", "frame_s", "checkpoint_s", "stride", "cycles", "cfl")},
    }
    lines = [f"{key} = {json.dumps(value, allow_nan=False)}" for key, value in values.items()]
    for face in scene["boundaries"]:
        t = face.get("temperature_c")
        adiabatic = t is None and face["type"] in ("wall", "slip")
        lines.extend(
            [
                "",
                "[[face]]",
                f"kind = {FACES.index(face['type'])}",
                f"speed = {face.get('speed', 0)}",
                "temperature = " + ("nan" if adiabatic else str(0 if t is None else t - air["ambient_c"])),
            ]
        )
    for source in scene["sources"]:
        sigma = [v * 1e-3 for v in source["sigma_mm"]]
        knots = [
            [
                t,
                factor * source["power_w"],
                *[(a + b) * 1e-3 for a, b in zip(source["position_mm"], (x, y, z), strict=True)],
                radial,
                axial,
            ]
            for t, factor, x, y, z, radial, axial in profile_rows(source)
        ]
        lines.extend(["", "[[source]]", "sigma_m = " + json.dumps(sigma), "knots = " + json.dumps(knots)])
    return "\n".join(lines) + "\n"


def save_scene(path, scene, assets, *, parts=None):
    """Portable, editable scene with embedded geometry. No absolute mesh paths."""
    validate(scene, assets)
    path = Path(path)
    if path.name.lower() == "scene.candle" and (path.parent / "job.json").is_file():
        raise ValueError("计算记录中的场景是恢复依据，请另存到其他位置。")
    tmp = path.with_name(f".{uuid.uuid4().hex}.tmp")
    arrays = {"mesh_" + m["id"]: assets[m["id"]] for m in scene["meshes"]}
    if parts is not None:
        # Replay uses the triangles that were sampled, even after updates
        # to the procedural rotor. Imported triangles are already embedded.
        metadata = []
        for part in parts:
            if part.owner in ("rotor", "stand"):
                arrays[f"part_{len(metadata)}"] = part.triangles
                metadata.append([part.name, part.role, part.color, part.friction, part.owner])
        arrays["builtins"] = np.array(json.dumps(metadata, ensure_ascii=False))
    arrays["scene"] = np.array(json.dumps(scene, ensure_ascii=False, allow_nan=False))
    if sum(a.nbytes + 256 for a in arrays.values()) > MAX_SCENE_BYTES:
        raise ValueError("场景过大，请精简模型后再保存")
    try:
        with tmp.open("xb") as f:
            np.savez_compressed(f, **arrays)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_scene(path):
    path = Path(path)
    if path.is_dir():
        path = path / "scene.candle"
    if path.suffix.lower() == ".json":
        scene, assets = json.loads(path.read_text(encoding="utf-8")), {}
    else:
        with zipfile.ZipFile(path) as z:
            if sum(i.file_size for i in z.infolist()) > MAX_SCENE_BYTES:
                raise ValueError("场景文件过大")
        with np.load(path, allow_pickle=False) as data:
            scene = json.loads(str(data["scene"]))
            assets = {m["id"]: data["mesh_" + m["id"]] for m in scene["meshes"]}
    return validate(scene, assets), assets


def job_parts(directory, scene, assets):
    with np.load(Path(directory) / "scene.candle", allow_pickle=False) as archive:
        if "builtins" not in archive:
            return build_parts(scene, assets)
        metadata = json.loads(str(archive["builtins"]))
        parts = [
            Part(name, role, color, archive[f"part_{i}"], skin, owner)
            for i, (name, role, color, skin, owner) in enumerate(metadata)
        ]
    return build_parts(scene, assets, parts)


def prepare(scene, assets, output=DEFAULT_OUTPUT):
    """Create a new run without ever overwriting another one."""
    scene = copy.deepcopy(validate(scene, assets))
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    check_space(output, scene)
    parts = build_parts(scene, assets)
    samples = markers(scene, parts)
    check_space(output, scene, extra=samples.nbytes + sum(a.nbytes for a in assets.values()))
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    job = output / (stamp + "-" + uuid.uuid4().hex[:6])
    job.mkdir()
    save_scene(job / "scene.candle", scene, assets, parts=parts)
    samples.T.tofile(job / "markers.f32")
    (job / "case.toml").write_text(solver_input(scene), encoding="utf-8")
    (job / "frames").mkdir()
    dump_json(
        job / "job.json",
        {
            "name": scene["name"],
            "created": stamp,
            "markers": len(samples),
            "cells": scene["grid"]["cells"],
            "version": 1,
            "duration_s": scene["run"]["duration_s"],
        },
    )
    return job
