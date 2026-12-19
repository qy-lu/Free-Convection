"""A lazy run reader and a turn-by-turn comparison independent of the solver."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .case import ROOT, job_parts, load_scene


def target_time(path, default):
    saved = Path(path) / "target_s"
    return float(saved.read_text(encoding="ascii")) if saved.exists() else default


@dataclass(frozen=True)
class Sample:
    index: int
    time: float
    step: int
    angle: float
    rpm: float
    torque: float
    peak: float
    speed: float
    divergence: float
    dt: float
    wall: float

    @classmethod
    def parse(cls, line):
        fields = line.strip().split(",")
        return cls(int(fields[0]), float(fields[1]), int(fields[2]), *map(float, fields[3:]))


def last_time(folder):
    """Read just the last complete record, including while the solver is appending."""
    history = Path(folder) / "history.csv"
    if history.exists():
        with history.open("rb") as file:
            file.seek(max(0, history.stat().st_size - 1024))
            for data in reversed(file.read().splitlines(keepends=True)):
                if data.endswith(b"\n") and data[:1].isdigit():
                    return Sample.parse(data.decode("ascii")).time
    return 0.0


class Result:
    def __init__(self, directory):
        self.path = Path(directory)
        self.scene, self.assets = load_scene(self.path)
        self.parts = job_parts(self.path, self.scene, self.assets)
        grid = self.scene["grid"]
        self.stride = self.scene["run"]["stride"]
        self.dims = tuple((n + self.stride - 1) // self.stride for n in grid["cells"])
        self.spacing = self.stride * grid["spacing_mm"]
        self.origin = (0.5 - 0.5 * np.array([*grid["cells"][:2], 0])) * grid["spacing_mm"]
        self.rows = []
        self._anchor = b""
        self._offset = 0
        self.target = self.scene["run"]["duration_s"]
        self.refresh()

    def refresh(self):
        self.target = target_time(self.path, self.target)
        path = self.path / "history.csv"
        if not path.is_file():
            return
        # A long live run may append thousands of records. Seek to the last
        # complete line, re-reading the prefix only after a restart rewound it.
        with path.open("rb") as stream:
            stream.seek(self._offset)
            if not self.rows or stream.readline() != self._anchor:
                stream.seek(0)
                if not stream.readline().endswith(b"\n"):
                    return
                self.rows = []
            while (data := stream.readline()).endswith(b"\n"):
                row = Sample.parse(data.decode("ascii"))
                if row.index != len(self.rows) or (self.rows and row.time <= self.rows[-1].time):
                    raise ValueError("结果时间轴不连续")
                self.rows.append(row)
                self._offset, self._anchor = stream.tell() - len(data), data

    def frame(self, index):
        path = self.path / "frames" / f"{self.rows[index].index:08d}.f16"
        if path.stat().st_size != np.prod(self.dims) * 8:
            raise ValueError(f"帧大小异常 {path.name}")
        return np.memmap(path, dtype="<f2", mode="r", shape=(4, *self.dims[::-1]))

    def field(self, index, name):
        frame = self.frame(index)
        if name == "temperature":
            return frame[0].astype(np.float32) + self.scene["air"]["ambient_c"]
        if name == "rise":
            return frame[0].astype(np.float32)
        if name == "vertical":
            return frame[3].astype(np.float32)
        if name == "speed":
            return np.sqrt(np.einsum("izyx,izyx->zyx", frame[1:], frame[1:], dtype=np.float32))
        raise ValueError(name)

    def vtk(self, index):
        import pyvista as pv

        f = self.frame(index).reshape(4, -1).astype(np.float32)
        grid = pv.ImageData(dimensions=self.dims, spacing=(self.spacing,) * 3, origin=self.origin)
        grid["T_C"] = f[0] + self.scene["air"]["ambient_c"]
        grid["U_m_s"] = f[1:].T
        return grid

    def geometry(self, index, role="all"):
        """Triangular surface at a saved angle in scene coordinates (mm)."""
        from .geometry import transform
        from .viewer import surface

        parts = []
        ids = []
        pivot = np.asarray(self.scene["rotor"]["pivot_mm"])
        angle = np.rad2deg(self.rows[index].angle)
        for i, part in enumerate(self.parts):
            if role != "all" and part.role != role:
                continue
            tri = part.triangles
            if part.role == "rotor":
                tri = transform(tri - pivot, pivot, (0, 0, angle))
            poly = surface(tri)
            ids.append(np.full(poly.n_cells, i, dtype=np.int32))
            parts.append(poly)
        if not parts:
            raise ValueError("此任务不包含所选类型的模型")
        for poly, part_ids in zip(parts, ids, strict=True):
            poly.cell_data["part_id"] = part_ids
        return parts[0].merge(parts[1:], merge_points=False) if len(parts) > 1 else parts[0]


@lru_cache(maxsize=1)
def reference():
    values = np.loadtxt(ROOT / "reference/turns.csv", delimiter=",", skiprows=1, ndmin=2)
    values.setflags(write=False)
    return values


def angle_at(a, b, t):
    """Hermite interpolation of unwrapped angle using the two saved speeds."""
    dt = b.time - a.time
    f = min(1, max(0, (t - a.time) / dt))
    return (
        a.angle
        + (b.angle - a.angle) * f * f * (3 - 2 * f)
        + (dt * np.pi / 30) * f * (1 - f) * ((1 - f) * a.rpm - f * b.rpm)
    )


def write_comparison(path, table):
    path = Path(path)
    if path.suffix.lower() != ".csv" or (
        path.name.lower() == "history.csv" and (path.parent / "job.json").exists()
    ):
        raise ValueError("请选择独立的 CSV 文件，保留原始计算记录")
    np.savetxt(
        path,
        table,
        delimiter=",",
        fmt="%.6f",
        comments="",
        header="start_video_s,end_video_s,video_rpm,simulation_rpm,error_rpm",
    )


def compare(rows, ignition=6.4):
    """Match *intervals*, not instantaneous speeds at the nearest output frame."""
    t = np.array([r.time for r in rows]) + ignition
    angle = np.array([r.angle for r in rows])
    observed = reference()
    if len(t) < 2:
        raise ValueError("还没有可供比较的完整转动区间")
    subset = observed[(observed[:, 0] >= t[0]) & (observed[:, 1] <= t[-1])]
    if not len(subset):
        raise ValueError("结果时长还未覆盖视频中的一个整圈")
    start, end, measured = subset.T

    def interp(x):
        return np.interp(x, t, angle)

    model = -(interp(end) - interp(start)) * 30.0 / np.pi / (end - start)
    error = model - measured
    metrics = dict(
        intervals=len(end),
        mae_rpm=float(np.abs(error).mean()),
        rmse_rpm=float(np.sqrt((error**2).mean())),
        max_error_rpm=float(np.abs(error).max()),
        first_rpm=float(model[0]),
        last_rpm=float(model[-1]),
        last_measured_rpm=float(measured[-1]),
        turns=float((interp(start[0]) - interp(end[-1])) / (2 * np.pi)),
        observed_turns=1 + (len(subset) - 1) / 5,
    )
    return metrics, np.column_stack((subset, model, error))
