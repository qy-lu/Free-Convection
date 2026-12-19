"""PyVista scene shared by the editor, playback, and headless image export."""

from pathlib import Path

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from vtkmodules.vtkCommonDataModel import vtkPiecewiseFunction
from vtkmodules.vtkRenderingCore import (
    vtkCellPicker,
    vtkColorTransferFunction,
    vtkVolume,
    vtkVolumeProperty,
)
from vtkmodules.vtkRenderingVolumeOpenGL2 import vtkOpenGLGPUVolumeRayCastMapper

from .case import profile_rows
from .geometry import build_parts, clean, ring_profile

# Perceptual ramps stay fixed when scrubbing. No per-frame min/max flicker.
HEAT = ["#182944", "#354c91", "#824695", "#ca456a", "#f8753d", "#ffbb60", "#fff7bd"]
WIND = ["#142a46", "#235b96", "#238db1", "#28beb7", "#7cdcaf", "#dfed96", "#fff4af"]
VERTICAL = ["#3057a4", "#359ccc", "#99d3ec", "#26384d", "#f6b25e", "#ed694f", "#f83f47"]
FIELDS = {
    "rise": ("温升", "K", HEAT),
    "temperature": ("温度", "°C", HEAT),
    "speed": ("流速", "m/s", WIND),
    "vertical": ("竖直速度", "m/s", VERTICAL),
}


def rgb(value):
    return tuple(int(value[i : i + 2], 16) / 255 for i in (1, 3, 5))


def ramp(colors):
    return LinearSegmentedColormap.from_list("candle", colors, N=256)


def surface(triangles):
    pts = clean(triangles).reshape(-1, 3)
    faces = np.arange(len(pts), dtype=np.int64).reshape(-1, 3)
    poly = pv.PolyData.from_regular_faces(pts, faces)
    return poly.clean(tolerance=1e-7, absolute=True, polys_to_lines=False)


def source_at(source, t):
    # Position the glyph at the power-weighted centroid of the two active
    # distributions, including during ignition and shutoff.
    schedule = np.asarray(list(profile_rows(source)), dtype=float)
    i = np.searchsorted(schedule[:, 0], t, side="right")
    a, b = schedule[max(i - 1, 0)], schedule[min(i, len(schedule) - 1)]
    f = 0 if b[0] == a[0] else (t - a[0]) / (b[0] - a[0])
    factor = (1 - f) * a[1] + f * b[1]
    weight = f * b[1] / factor if factor > 0 else f
    point = (1 - weight) * a + weight * b
    pos = np.asarray(source["position_mm"]) + point[2:5]
    sigma = np.asarray(source["sigma_mm"]) * point[[5, 5, 6]]
    return pos, source["power_w"] * factor, sigma


def rotation(pivot, angle):
    c, s = np.cos(angle), np.sin(angle)
    mat = np.eye(4)
    mat[:2, :2] = ((c, -s), (s, c))
    mat[:3, 3] = np.asarray(pivot) - mat[:3, :3] @ pivot
    return mat


class View:
    def __init__(self, plotter, *, axes=True):
        self.plot = plotter
        self.axes = axes
        self.scene = self.result = self.grid = None
        self.show_domain = True
        self.show_mesh = True
        self.show_sources = True
        self.wire = False
        self.mode = "volume"
        self.field = "rise"
        self.axis = 1
        self.fraction = 0.50
        self.limit = 0.0
        self.isovalue = 0.25
        self.opacity = 1.0
        self._field_actors = []
        self._field_key = None
        self._index = -1
        self.selected = None
        self._selection = None
        self.plot.set_background("#101925", top="#24374a")
        self.plot.disable_parallel_projection()
        self.plot.enable_anti_aliasing("msaa", multi_samples=4)
        if axes:
            self.plot.add_axes(color="#bdcad8", viewport=(0, 0, 0.129, 0.152))

    def _mesh(self, obj, **kwargs):
        return self.plot.add_mesh(obj, render=False, reset_camera=False, **kwargs)

    def _lighting(self):
        self.plot.remove_all_lights()
        for direction, color, intensity in [
            ((-0.5, -1, 1.6), "#fff4da", 0.88),
            ((0.45, 0.8, 0.75), "#b7d7ff", 0.80),
            ((0.8, -0.35, 0.45), "#e2edff", 0.42),
            ((0, -1, -0.4), "#ffd4ae", 0.46),
        ]:
            self.plot.add_light(
                pv.Light(
                    position=direction,
                    focal_point=(0, 0, 0),
                    color=color,
                    intensity=intensity,
                    light_type="scene light",
                )
            )

    def _floor(self):
        a, b, height = self.extent
        x0, x1, y0, y1 = -a / 2, a / 2, -b / 2, b / 2
        width = max(a, b)
        delta = 10 ** np.floor(np.log10(width / 8))
        if width / delta > 24:
            delta *= 5
        lines = []
        for x in np.arange(0, a / 2 + 1e-6, delta):
            for u in {x, -x} if x else [0]:
                lines += [(u, y0, 0), (u, y1, 0)]
        for y in np.arange(0, b / 2 + 1e-6, delta):
            for v in {y, -y} if y else [0]:
                lines += [(x0, v, 0), (x1, v, 0)]
        grid = pv.line_segments_from_points(np.asarray(lines, dtype=float))
        self.floor = self._mesh(
            grid, color="#647e96", opacity=0.27, line_width=1, lighting=False, pickable=False
        )
        self.box = self._mesh(
            pv.Box((x0, x1, y0, y1, 0, height)).outline(),
            color="#8ba7be",
            opacity=0.33,
            lighting=False,
            pickable=False,
        )
        if self.scene["stand"]:
            for i in range(6):
                disk = pv.Disc(center=(-11, 0, 0.15 + 0.01 * i), inner=0, outer=48 - i * 3, c_res=96)
                self._mesh(disk, lighting=False, color="#080e15", opacity=0.14, pickable=False)

    def set_scene(self, scene, assets, *, reset=True, parts=None):
        self.clear_field()
        self.plot.clear()
        self._lighting()
        self.scene, self.result = scene, None
        self._index = -1
        self._selection = None
        self.extent = np.asarray(scene["grid"]["cells"]) * scene["grid"]["spacing_mm"]
        self._floor()
        self.parts = parts if parts is not None else build_parts(scene, assets)
        self.solids = []
        for index, part in enumerate(self.parts):
            obj = surface(part.triangles)
            actor = self._mesh(
                obj,
                name=f"surface{index}",
                color=part.color,
                ambient=0.34,
                diffuse=0.68,
                specular=0.55,
                specular_power=39,
                smooth_shading=True,
                split_sharp_edges=True,
                edge_color="#93bee8",
                opacity=0.30 if part.role == "guide" else 1,
            )
            self.solids.append((actor, part))
        self.hotspots, self.wick = [], None
        if scene["stand"] and scene["sources"]:
            self.wick = self._mesh(
                pv.Cylinder(center=(0, 0, 0.5), direction=(0, 0, 1), height=1, radius=0.66),
                color="#f6d3a3",
                ambient=0.65,
                pickable=False,
            )
        for i in range(len(scene["sources"])):
            core = surface(
                ring_profile([0, 0.52, 0.64, 0.46, 0.2, 0], [-1.05, -0.74, -0.25, 0.38, 0.92, 1.28], 32)
            )
            gold = self._mesh(core, color="#fff3b3", lighting=False, name=f"heat{i}")
            halo = self._mesh(
                core, name=f"halo{i}", color="#ff9027", opacity=0.28, lighting=False, pickable=False
            )
            self.hotspots.append((gold, halo))
        self.move_parts(0, np.deg2rad(scene["rotor"]["initial_deg"]))
        self.visibility()
        if reset:
            self.camera("perspective", render=False)
        self.plot.reset_camera_clipping_range()
        self.plot.render()

    def move_parts(self, t, angle):
        matrix = rotation(self.scene["rotor"]["pivot_mm"], angle)
        for actor, part in self.solids:
            if part.role == "rotor":
                actor.user_matrix = matrix
        for i, (source, (gold, halo)) in enumerate(zip(self.scene["sources"], self.hotspots, strict=False)):
            if self.result is None:
                pos = np.asarray(source["position_mm"])
                power, sigma = source["power_w"], np.asarray(source["sigma_mm"])
            else:
                pos, power, sigma = source_at(source, t)
            for actor, factor in ((gold, 1), (halo, 1.35)):
                actor.position = pos
                actor.scale = sigma * factor
                actor.SetVisibility(bool(self.show_sources and (power > 0 or self.result is None)))
            gold.prop.color = "#fff3b3" if power > 0 else "#8fa3b6"
            if i == 0 and self.wick is not None:
                base = np.array([4.5, 0, 31.5])
                tip = pos - [0, 0, 0.65 * sigma[2]]
                visible = self.show_mesh and np.linalg.norm(tip - base) < 25 and tip[2] > 31.5
                self.wick.SetVisibility(bool(visible))
                if visible:
                    matrix = np.eye(4)
                    matrix[:3, 2] = tip - base
                    matrix[:3, 3] = base
                    self.wick.user_matrix = matrix

    def pick(self, x, y):
        picker = vtkCellPicker()
        picker.SetTolerance(0.002)
        picker.PickFromListOn()
        choices = [(a, p.owner) for a, p in self.solids] + [
            (a, i) for i, (a, _) in enumerate(self.hotspots)
        ]
        for actor, _ in choices:
            if actor.GetVisibility():
                picker.AddPickList(actor)
        if picker.Pick(x, y, 0, self.plot.renderer):
            hit = picker.GetActor()
            return next((key for actor, key in choices if actor == hit), None)
        return None

    def select(self, key):
        if self._selection is not None:
            self.plot.remove_actor(self._selection, render=False)
            self._selection = None
        self.selected = key
        if self.result is not None or key is None:
            self.plot.render()
            return
        if isinstance(key, int):
            source = self.scene["sources"][key]
            shape = pv.Sphere(radius=1, theta_resolution=16, phi_resolution=12)
            shape.points *= 2 * np.array(source["sigma_mm"])
            shape.points += np.array(source["position_mm"])
            self._selection = self._mesh(
                shape,
                style="wireframe",
                line_width=1,
                color="#ffba54",
                opacity=0.56,
                pickable=False,
                lighting=False,
            )
        else:
            bounds = np.asarray([a.bounds for a, p in self.solids if p.owner == key])
            if len(bounds):
                box = np.column_stack([bounds[:, ::2].min(0) - 1, bounds[:, 1::2].max(0) + 1]).ravel()
                corners = pv.Box(box).outline_corners(factor=0.12)
                self._selection = self._mesh(
                    corners, color="#66dfd0", line_width=2, pickable=False, lighting=False
                )
        self.plot.render()

    def visibility(self):
        self.floor.SetVisibility(self.show_domain)
        self.box.SetVisibility(self.show_domain)
        for actor, _ in self.solids:
            actor.SetVisibility(self.show_mesh)
            actor.prop.show_edges = self.wire
        for group in self.hotspots:
            for actor in group:
                actor.SetVisibility(self.show_sources)

    def camera(self, mode="perspective", render=True):
        camera = self.plot.camera
        bounds = np.array([a.bounds for a, _ in self.solids])
        if len(bounds) and mode != "domain":
            lo, hi = bounds[:, ::2].min(0), bounds[:, 1::2].max(0)
            for source in self.scene["sources"]:
                p = np.array(source["position_mm"])
                lo, hi = np.minimum(lo, p), np.maximum(hi, p)
        else:
            lo, hi = self.extent * [-0.5, -0.5, 0], self.extent * [0.5, 0.5, 1]
        center, span = (lo + hi) * 0.5, np.maximum(hi - lo, 5)
        direction = np.array(
            {"front": (0, -1, 0), "top": (0, 0, 1), "side": (1, 0, 0)}.get(mode, (0.5, -1, 0.45)), float
        )
        if mode in ("perspective", "domain"):
            center[2] += span[2] * 0.035
        size = self.plot.window_size
        aspect = max(size[0] / max(1, size[1]), 0.35)
        h = span[1] if mode == "top" else span[2]
        width = span[1] if mode == "side" else span[0]
        projected = max(h, width / aspect)
        if mode in ("perspective", "domain"):
            projected = max(span[2] + 0.30 * max(span[:2]), max(span[:2]) / aspect)
        camera.parallel_projection = True
        camera.position = center + direction * max(self.extent) * 3
        camera.focal_point = center
        camera.up = (0, 1, 0) if mode == "top" else (0, 0, 1)
        camera.parallel_scale = float(projected * 0.595)
        self.plot.reset_camera_clipping_range()
        if render:
            self.plot.render()

    def open(self, result, frame=-1, *, reset=True):
        self.set_scene(result.scene, result.assets, reset=reset, parts=result.parts)
        self.result = result
        if result.rows:
            self.frame(frame)

    def scale(self):
        if self.field in ("temperature", "rise"):
            high = self.limit or 400.0
            lo = self.scene["air"]["ambient_c"] if self.field == "temperature" else 0.0
            return lo, lo + high
        high = self.limit or 1.0
        return (-high if self.field == "vertical" else 0.0), high

    def clear_field(self):
        for actor in self._field_actors:
            self.plot.renderer.RemoveViewProp(actor)
        self._field_actors.clear()
        self._field_key = None
        self.grid = None

    def _volume(self, lo, hi, colors):
        mapper = vtkOpenGLGPUVolumeRayCastMapper()
        mapper.SetInputData(self.grid)
        mapper.SetBlendModeToComposite()
        mapper.SetAutoAdjustSampleDistances(False)
        mapper.SetSampleDistance(self.result.spacing * 0.45)
        lookup, opacity = vtkColorTransferFunction(), vtkPiecewiseFunction()
        for value, color in zip(np.linspace(lo, hi, len(colors)), colors, strict=True):
            lookup.AddRGBPoint(value, *rgb(color))
        for f, a in [
            (0, 0),
            (0.01, 0),
            (0.04, 0.024),
            (0.15, 0.060),
            (0.42, 0.108),
            (0.8, 0.185),
            (1.0, 0.29),
        ]:
            for value in [hi * f, -hi * f] if self.field == "vertical" else [lo + (hi - lo) * f]:
                opacity.AddPoint(value, min(1.0, a * self.opacity))
        prop = vtkVolumeProperty()
        prop.SetColor(lookup)
        prop.SetScalarOpacity(opacity)
        prop.SetScalarOpacityUnitDistance(2.5)
        prop.SetInterpolationTypeToLinear()
        prop.ShadeOff()
        volume = vtkVolume()
        volume.SetMapper(mapper)
        volume.SetProperty(prop)
        volume.PickableOff()
        self.plot.renderer.AddVolume(volume)
        self._field_actors.append(volume)

    def _plane(self, values):
        axis = self.axis
        dims = list(self.result.dims)
        origin = self.result.origin.copy()
        loc = round((dims[axis] - 1) * self.fraction)
        dims[axis] = 1
        origin[axis] += loc * self.result.spacing
        values = np.take(values, loc, axis=2 - axis).ravel()
        return dims, origin, values, loc

    def _arrows(self, index, lo, hi):
        data = self.result.frame(index)
        _, _, _, loc = self._plane(data[0])
        step = max(1, round(max(self.result.dims) / 34))
        slices = [slice(None, None, step)] * 3
        slices[2 - self.axis] = slice(loc, loc + 1)
        vel = data[(slice(1, 4), *slices)].reshape(3, -1).T.astype(float)
        coords = np.meshgrid(
            *[np.arange(n)[s] for n, s in zip(data.shape[1:], slices, strict=True)], indexing="ij"
        )
        coords = np.column_stack([x.ravel() for x in reversed(coords)])
        norm = np.linalg.norm(vel, axis=1)
        keep = norm > 0.009
        if not keep.any():
            return
        pts = pv.PolyData(coords[keep] * self.result.spacing + self.result.origin)
        pts["direction"] = vel[keep]
        pts["scale"] = np.minimum(1, np.sqrt(norm[keep])) * step * self.result.spacing * 1.8
        pts["speed"] = norm[keep]
        shape = pts.glyph(orient="direction", scale="scale", factor=1, geom=pv.Arrow())
        self._field_actors.append(
            self._mesh(
                shape,
                name="flow",
                scalars="speed",
                clim=(0, hi),
                cmap=ramp(WIND),
                show_scalar_bar=False,
                lighting=False,
                pickable=False,
            )
        )

    def frame(self, index):
        self._index = index % len(self.result.rows)
        row = self.result.rows[self._index]
        self.move_parts(row.time, row.angle)
        lo, hi = self.scale()
        colors = FIELDS[self.field][2]
        key = (self.mode, self.field, self.axis, self.fraction, lo, hi, self.isovalue, self.opacity)
        if key != self._field_key or self.mode in ("iso", "arrows"):
            self.clear_field()
        if self.mode == "arrows":
            self._arrows(index, lo, hi)
        elif self.mode != "mesh":
            dims, origin = self.result.dims, self.result.origin
            values = self.result.field(index, self.field)
            if self.mode == "slice":
                dims, origin, values, _ = self._plane(values)
            if self.grid is None:
                self.grid = pv.ImageData(dimensions=dims, spacing=(self.result.spacing,) * 3, origin=origin)
                self.grid.point_data["field"] = values.ravel()
                if self.mode == "volume":
                    self._volume(lo, hi, colors)
                elif self.mode == "slice":
                    self._field_actors.append(
                        self._mesh(
                            self.grid,
                            scalars="field",
                            clim=(lo, hi),
                            cmap=ramp(colors),
                            lighting=False,
                            show_scalar_bar=False,
                            opacity=min(1, 0.82 * self.opacity),
                            pickable=False,
                            name="flow",
                        )
                    )
                else:
                    level = lo + (hi - lo) * self.isovalue
                    iso = self.grid.contour([level], method="flying_edges", scalars="field")
                    if iso.n_points:
                        self._field_actors.append(
                            self._mesh(
                                iso,
                                name="flow",
                                color=colors[-2],
                                opacity=min(1, 0.58 * self.opacity),
                                smooth_shading=True,
                                pickable=False,
                            )
                        )
            else:
                self.grid.point_data["field"][:] = values.ravel()
                self.grid.GetPointData().GetScalars().Modified()
                self.grid.Modified()
        self._field_key = key
        self.plot.render()


def screenshot(result, index, filename, mode="volume", field="rise"):
    plot = pv.Plotter(off_screen=True, window_size=(1280, 1100))
    try:
        view = View(plot, axes=True)
        view.mode, view.field = mode, "speed" if mode == "arrows" else field
        view.open(result, index)
        row = result.rows[index]
        plot.add_text(
            f"CANDLE FLOW     /     {row.time:05.2f} s     /     {row.rpm:+.2f} rpm",
            position="upper_left",
            color="#e8f0fa",
            font_size=12,
            font="courier",
        )
        if mode in ("volume", "slice", "arrows"):
            lo, hi = view.scale()
            title = {
                "rise": "Temperature rise (K)",
                "speed": "Speed (m/s)",
                "temperature": "Temperature (C)",
                "vertical": "Vertical velocity (m/s)",
            }[view.field]
            lut = pv.LookupTable(cmap=ramp(FIELDS[view.field][2]), scalar_range=(lo, hi))
            mapper = pv.DataSetMapper()
            mapper.lookup_table = lut
            mapper.scalar_range = (lo, hi)
            plot.add_scalar_bar(
                title=title,
                mapper=mapper,
                n_labels=5,
                color="#ebf3ff",
                fmt="%g",
                height=0.055,
                width=0.45,
                position_x=0.515,
                position_y=0.04,
                title_font_size=17,
                label_font_size=15,
            )
        plot.screenshot(str(Path(filename)))
    finally:
        plot.close()
