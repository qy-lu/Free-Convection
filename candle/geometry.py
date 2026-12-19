"""Triangle geometry in millimetres, common to the solver and viewer."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

BLUE = "#2857bf"
DEEP = "#193f9b"
BRASS = "#df9762"
BRONZE = "#a36137"
GREEN = "#2d766e"
WAX = "#408881"


@dataclass
class Part:
    name: str
    role: str  # rotor, fixed, guide
    color: str
    triangles: np.ndarray
    friction: float
    owner: str


def quads(a, b, c, d):
    a, b, c, d = np.broadcast_arrays(a, b, c, d)
    return np.stack((a, b, c, a, c, d), axis=-2).reshape(-1, 3, 3)


def join(*pieces):
    return np.concatenate(pieces).astype(np.float64, copy=False)


def transform(triangles, xyz=(0, 0, 0), angles=(0, 0, 0), scale=1):
    x, y, z = np.deg2rad(angles)
    a, b, c = np.cos([x, y, z])
    d, e, f = np.sin([x, y, z])
    rot = (
        np.array([[c, -f, 0], [f, c, 0], [0, 0, 1]])
        @ np.array([[b, 0, e], [0, 1, 0], [-e, 0, b]])
        @ np.array([[1, 0, 0], [0, a, -d], [0, d, a]])
    )
    return (triangles * scale) @ rot.T + xyz


def tube(start, end, r, n=12):
    direction = np.subtract(end, start, dtype=float)
    direction /= np.linalg.norm(direction)
    normal = np.cross(direction, (1, 0, 0) if abs(direction[0]) < 0.8 else (0, 1, 0))
    normal /= np.linalg.norm(normal)
    angle = np.linspace(0, np.pi * 2, n + 1)[:, None]
    offsets = r * (np.cos(angle) * normal + np.sin(angle) * np.cross(direction, normal))
    a, b = offsets + start, offsets + end
    return quads(a[:-1], a[1:], b[1:], b[:-1])


def ring_profile(radius, z, n=80, lobes=0):
    angle = np.linspace(0, np.pi * 2, n + 1)
    r = np.asarray(radius)[:, None] * (1 + 0.065 * np.cos(lobes * angle) if lobes else 1)
    x, y = r * np.cos(angle), r * np.sin(angle)
    p = np.stack((x, y, np.broadcast_to(np.asarray(z)[:, None], x.shape)), axis=-1)
    return quads(p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:])


def blade(radius, count, pitch):
    # Slanted, tapered stampings with rounded tips and a narrow radial tab.
    tilt = np.deg2rad(pitch)
    span = np.array([0.226, 0.292, 0.30, 0.315, 0.34, 0.85, 0.872, 0.887, 0.893])
    half = np.array([0.045, 0.045, 0.17, 0.214, 0.231, 0.231, 0.225, 0.207, 0.162])
    half *= 10 / count
    x = radius * span
    width = x * np.tan(half)
    side = np.array([0, np.cos(tilt), np.sin(tilt)])
    axis = np.column_stack((x, np.zeros((len(x), 2))))
    a, b = axis + width[:, None] * side, axis - width[:, None] * side
    tab = np.array(
        [[0.88 * radius, -0.57, 0], [0.88 * radius, 0.57, 0], [radius, 0.57, 0], [radius, -0.57, 0]]
    )
    return join(quads(a[:-1], b[:-1], b[1:], a[1:]), quads(*tab))


def pendant(mirrored=False):
    # A cut-metal silhouette in the local x-z plane. Visual and aerodynamic
    # representations use the same strips (no hidden drag disk).
    def ribbon(points, widths):
        p = np.array([[x, 0, z] for x, z in points], float)
        v = np.gradient(p, axis=0)
        normal = np.cross(v, [0, 1, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        edge = normal * np.array(widths)[:, None] / 2
        a, b = p - edge, p + edge
        return quads(a[:-1], a[1:], b[1:], b[:-1])

    a = np.linspace(0, 2 * np.pi, 17)
    head = np.column_stack((1.65 * np.cos(a), np.zeros_like(a), -1.85 + 1.85 * np.sin(a)))
    fan = np.stack([head[:-1], head[1:], np.broadcast_to([0, 0, -1.85], head[1:].shape)], axis=1)
    result = join(
        fan,
        ribbon([(0, -3), (-1, -5), (-1.4, -9), (0, -13), (1.5, -15)], [1.35, 3.8, 2.6, 4.5, 2.4]),
        ribbon([(-2, -5), (-5, -6), (-8, -9), (-10, -9.5)], [2.0, 1.5, 0.95, 0.5]),
        ribbon([(0, -5), (3, -5.5), (6, -3), (8, -1)], [1.8, 1.4, 1, 0.55]),
        ribbon([(-0.8, -13), (-1, -19), (3.0, -25), (4, -29)], [3, 2.3, 1.55, 0.75]),
        ribbon([(1, -14), (6, -16.5), (3.5, -20.5), (3.6, -23)], [2.8, 2.1, 1.4, 0.6]),
    )
    if mirrored:
        result[:, :, 0] *= -1
    return result


def lantern(rotor):
    r = rotor["radius_mm"]
    n = rotor["blades"]
    pitch = rotor["pitch_deg"]
    pivot = np.array(rotor["pivot_mm"])
    parts = []

    def add(name, color, mesh, friction=None):
        parts.append(
            Part(
                name, "rotor", color, mesh + pivot, rotor["skin"] if friction is None else friction, "rotor"
            )
        )

    one = blade(r, n, pitch)
    add("叶片", BLUE, join(*(transform(one, angles=(0, 0, i * 360 / n)) for i in range(n))))
    add(
        "轴帽",
        DEEP,
        ring_profile(r * np.array([0.0, 0.045, 0.095, 0.115, 0.24]), [4.8, 4.4, 3.1, 0.15, 0], 48),
    )
    # The scalloped rim rotates with the blades. Count the five suspensions
    # separately from the ten blade passages.
    a = np.linspace(0, np.pi * 2, 241)
    z = -(0.285 + 0.15 * np.sin(5 * a) ** 2 + 0.46 * np.maximum(0, np.cos(10 * a)) ** 4) * r
    top = np.column_stack((r * np.cos(a), r * np.sin(a), np.zeros_like(a)))
    bottom = top.copy()
    bottom[:, 2] = z
    rim = ring_profile(r * np.array([0.94, 0.97, 0.995, 1]), [0, 0.44, 0.37, 0], 120)
    add("转盘裙边", DEEP, join(rim, quads(top[:-1], top[1:], bottom[1:], bottom[:-1])))
    if rotor["pendants"]:
        wires, figures = [], []
        for i in range(5):
            yaw = i * 72 + 12
            wires.append(transform(tube((r + 0.4, 0, -3), (r + 0.4, 0, -35), 0.18, 6), angles=(0, 0, yaw)))
            figure = transform(pendant(i % 2), (r + 0.4, 0, -35), (0, 0, 45 + i * 19))
            figures.append(transform(figure, angles=(0, 0, yaw)))
        add("吊丝", "#dabe8b", join(*wires))
        add("吊饰", BRASS, join(*figures))
    return parts


def stand():
    dish = ring_profile([0, 36, 42, 45, 45], [5.5, 5.5, 7, 10, 11])
    stem = join(
        tube((-21, 0, 5.5), (-21, 0, 50), 1.15),
        tube((-21, 0, 50), (0, 0, 87), 1.15),
        tube((0, 0, 87), (0, 0, 143), 0.95),
    )
    candle = ring_profile(
        [0, 14, 19, 21, 21, 18, 12, 7, 0], [7.5, 7.5, 10, 15, 20, 26, 29, 32, 32], lobes=7
    )
    return [
        Part("底盘", "fixed", GREEN, dish + [-11, 0, 0], 0.6, "stand"),
        Part("支架", "fixed", GREEN, stem, 0.38, "stand"),
        Part("蜡烛", "fixed", WAX, candle + [4.5, 0, 0], 0.42, "stand"),
    ]


def import_mesh(path):
    import pyvista as pv

    path = Path(path)
    if path.suffix.lower() not in (".stl", ".obj", ".ply", ".vtp"):
        raise ValueError("支持 STL、OBJ、PLY 和 VTP 三角曲面")
    if not path.is_file():
        raise ValueError(f"找不到模型 {path}")
    mesh = pv.read(path)
    if not isinstance(mesh, pv.PolyData):
        raise ValueError("请选择曲面模型")
    mesh = mesh.triangulate().clean(tolerance=0, polys_to_lines=False)
    if not mesh.n_faces or mesh.n_faces > 2_000_000 or not np.isfinite(mesh.points).all():
        raise ValueError("模型为空、包含非法坐标或面数超过 200 万")
    # A two-sided display mesh can contain the same face in both directions.
    # Counting both would double the force on that sheet.
    faces = mesh.regular_faces
    _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    tris = np.asarray(mesh.points[faces[np.sort(first)]], float)
    return clean(tris)


def clean(t):
    t = np.asarray(t, dtype=np.float64)
    normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    keep = np.linalg.norm(normals, axis=1) > 1e-10
    if not keep.any() or not np.isfinite(t).all():
        raise ValueError("模型没有有效三角面")
    return t[keep]


def build_parts(scene, assets, builtins=None):
    if builtins is None:
        parts = stand() if scene["stand"] else []
        if scene["rotor"]["builtin"]:
            parts.extend(lantern(scene["rotor"]))
    else:
        parts = list(builtins)
    for mesh in scene["meshes"]:
        tri = assets[mesh["id"]]
        if mesh["center"]:
            tri = tri - (tri.max(axis=(0, 1)) + tri.min(axis=(0, 1))) / 2
        t = transform(tri, mesh["position_mm"], mesh["rotation_deg"], mesh["scale"])
        parts.append(Part(mesh["name"], mesh["role"], mesh["color"], t, mesh["skin"], mesh["id"]))
    return parts


def quadrature(triangles, spacing, limit=2_000_000):
    """Area and centroid of strips parallel to the shortest triangle edge.

    Long narrow facets (wires, posts) need O(length / spacing) samples.
    On a strip r0..r1 measured from the opposite vertex, the area element
    is proportional to r dr. Its exact mean r preserves the moment arm.
    """

    def expand(counts):
        total = int(counts.sum())
        if total > limit:
            raise ValueError("曲面采样点过多，请减小模型、简化面数或增大网格间距")
        rows = np.repeat(np.arange(len(counts)), counts)
        return rows, np.arange(total) - (np.cumsum(counts) - counts)[rows]

    t = clean(triangles)
    edges = np.linalg.norm(np.roll(t, -1, axis=1) - t, axis=2)
    edge = edges.argmin(axis=1)
    ids = np.arange(len(t))
    a, b, tip = t[ids, edge], t[ids, (edge + 1) % 3], t[ids, (edge + 2) % 3]
    normal = np.cross(a - tip, b - tip)
    twice_area = np.linalg.norm(normal, axis=1)
    normal /= twice_area[:, None]
    strips = np.ceil(edges.max(axis=1) / spacing).astype(np.int64)
    face, j = expand(strips)
    r0, r1 = j / strips[face], (j + 1) / strips[face]
    cells = np.ceil(edges.min(axis=1)[face] * r1 / spacing).astype(np.int64)
    strip, k = expand(cells)
    weights = (r1 - r0) * (r1 + r0)
    r = (2 / 3) * (r0 * r0 + r0 * r1 + r1 * r1) / (r0 + r1)
    u = ((k + 0.5) / cells[strip])[:, None]
    f = face[strip]
    point = tip[f] + r[strip, None] * (a[f] - tip[f] + u * (b[f] - a[f]))
    area = twice_area[f] * 0.5 * (weights / cells)[strip]
    return point, normal[f], area


def markers(scene, parts):
    """Pack surface samples column-major for coalesced access in Julia."""
    pivot = np.asarray(scene["rotor"]["pivot_mm"])
    h = scene["grid"]["spacing_mm"]
    n = np.asarray(scene["grid"]["cells"])
    extent = n * h
    output = []
    for part in parts:
        if part.role == "guide":
            continue
        moving = part.role == "rotor"
        p = part.triangles - pivot if moving else part.triangles
        if moving:
            r = np.linalg.norm(p[..., :2], axis=-1).max()
            xy = np.abs(pivot[:2]) + r
        else:
            xy = np.abs(p[..., :2]).max(axis=(0, 1))
        z = part.triangles[..., 2]
        if (xy > extent[:2] / 2 - h + 1e-6).any() or z.min() < h - 1e-6 or z.max() > extent[2] - h + 1e-6:
            raise ValueError(f"{part.name} 超出计算域，请为模型及旋转轨迹预留一格距离")
        point, normal, area = quadrature(p, 0.60 * h)
        # Produce the final precision as we go. A large imported surface
        # should not require two full double-precision marker tables.
        table = np.empty((len(point), 9), dtype="<f4")
        np.multiply(point, 1e-3, out=table[:, :3])
        table[:, 3:6] = normal
        np.multiply(area, 1e-6, out=table[:, 6])
        table[:, 7] = int(moving)
        table[:, 8] = part.friction
        output.append(table)
    if len(output) == 1:
        return output[0]
    return np.vstack(output) if output else np.empty((0, 9), "<f4")
