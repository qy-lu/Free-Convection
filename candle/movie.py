"""Render a silent MP4 from saved fields and unwrapped rotor angles."""

import bisect
import math
import os
import uuid
from pathlib import Path

import numpy as np
import pyvista as pv
from PySide6 import QtCore as C
from PySide6 import QtGui as G

from .results import angle_at, reference
from .viewer import FIELDS, View, source_at

WIDTH, HEIGHT = 1600, 900
LEFT = 936
CANVAS = "#101c29"
LINE = "#314457"
MUTED = "#9bb3c8"
TEXT = "#ebf3fb"
TEAL = "#6be2cd"
AMBER = "#ffb55f"


def draw_plot(painter, plot, x, y):
    pixels = np.ascontiguousarray(plot.screenshot(return_img=True, transparent_background=False))
    image = G.QImage(
        pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0], G.QImage.Format_RGB888
    )
    painter.drawImage(x, y, image)


def line(painter, color, x1, y1, x2, y2, width=1):
    painter.setPen(G.QPen(G.QColor(color), width, C.Qt.SolidLine, C.Qt.RoundCap))
    painter.drawLine(C.QPointF(x1, y1), C.QPointF(x2, y2))


def dot(painter, color, x, y, size):
    painter.setPen(C.Qt.NoPen)
    painter.setBrush(G.QColor(color))
    painter.drawEllipse(C.QPointF(x, y), size, size)


def text(painter, x, y, content, size=18, color=TEXT, *, bold=False, align="left", width=600):
    font = G.QFont("Microsoft YaHei UI")
    font.setPixelSize(size)
    font.setWeight(G.QFont.DemiBold if bold else G.QFont.Normal)
    painter.setFont(font)
    painter.setPen(G.QColor(color))
    flags = {"left": C.Qt.AlignLeft, "center": C.Qt.AlignHCenter, "right": C.Qt.AlignRight}
    painter.drawText(C.QRectF(x, y, width, size + 14), flags[align] | C.Qt.AlignVCenter, str(content))


class Movie:
    def __init__(self, result, field, show_reference):
        self.result = result
        self.times = [r.time for r in result.rows]
        self.reference = reference() if show_reference else np.empty((0, 3))
        self.minimum, self.maximum = self.rpm_range()
        self.plot = pv.Plotter(off_screen=True, window_size=(LEFT, HEIGHT))
        self.top = pv.Plotter(off_screen=True, window_size=(280, 280))
        self.main_view = View(self.plot, axes=False)
        self.main_view.field = field
        self.main_view.open(result, 0)
        self.main_view.box.SetVisibility(False)
        self.top_view = View(self.top, axes=False)
        scene = dict(result.scene, stand=False, sources=[])
        parts = result.parts
        moving = [part for part in parts if part.role == "rotor"]
        self.top_view.show_domain = False
        self.top_view.set_scene(scene, {}, parts=moving or parts)
        self.top.set_background(CANVAS)
        self.top_view.camera("top")
        if scene["rotor"]["builtin"] and not scene["meshes"]:
            pivot = np.array(scene["rotor"]["pivot_mm"])
            self.top.camera.position = pivot + [0, 0, max(self.top_view.extent) * 3]
            self.top.camera.focal_point = pivot
            self.top.camera.parallel_scale = scene["rotor"]["radius_mm"] * 1.30
            self.top.reset_camera_clipping_range()
        self.cached = {}
        self.image = G.QImage(WIDTH, HEIGHT, G.QImage.Format_RGB888)

    def close(self):
        self.top.close()
        self.plot.close()

    def rpm_range(self):
        values = [-row.rpm for row in self.result.rows] + list(self.reference[:, 2]) + [0.0, 1.0]
        return math.floor(1.06 * min(values)), math.ceil(1.08 * max(values))

    def volume(self, i):
        if i not in self.cached:
            self.cached[i] = self.result.field(i, self.main_view.field).ravel()
        return self.cached[i]

    def graph(self, p, time, speed):
        text(p, 978, 504, "转速   /   rpm", 20, bold=True)
        line(p, TEAL, 1197, 522, 1227, 522, 3)
        text(p, 1236, 507, "模拟", 16, MUTED)
        if len(self.reference):
            dot(p, AMBER, 1312, 522, 4)
            text(p, 1325, 507, "视频整圈均值", 16, MUTED)
        x0, x1, y0, y1 = 1042, 1544, 780, 571
        high, low = self.maximum, self.minimum

        def x(t):
            return x0 + (x1 - x0) * t / self.times[-1]

        def y(v):
            return y0 - (y0 - y1) * (v - low) / (high - low)

        for value in np.linspace(low, high, 5):
            line(p, LINE, x0, y(value), x1, y(value))
            text(p, 970, y(value) - 14, f"{value:g}", 15, MUTED, align="right", width=58)
        for t in np.linspace(0, self.times[-1], 5):
            text(p, x(t) - 35, y0 + 9, f"{t:.1f}", 15, MUTED, align="center", width=70)
        p.setPen(G.QPen(G.QColor(TEAL), 3.2, C.Qt.SolidLine, C.Qt.RoundCap, C.Qt.RoundJoin))
        points = [C.QPointF(x(r.time), y(-r.rpm)) for r in self.result.rows if r.time <= time]
        points.append(C.QPointF(x(time), y(speed)))
        p.drawPolyline(G.QPolygonF(points))
        for start, end, measured in self.reference:
            t = 0.5 * (start + end) - 6.4
            if 0 <= t <= self.times[-1]:
                dot(p, AMBER, x(t), y(measured), 3.3)
        line(p, "#7691a9", x(time), y0, x(time), y1)
        dot(p, TEAL, x(time), y(speed), 6.0)
        dot(p, CANVAS, x(time), y(speed), 2.7)
        text(p, 978, 832, "俯视顺时针为正", 15, MUTED)
        text(p, 1240, 832, "模拟时间（s）", 15, MUTED, align="right", width=320)

    def legend(self, p):
        name, unit, colors = FIELDS[self.main_view.field]
        lo, hi = self.main_view.scale()
        text(p, 43, 780, f"{name}   /   {unit}", 17, TEXT, bold=True)
        grad = G.QLinearGradient(46, 0, 346, 0)
        for i, color in enumerate(colors):
            grad.setColorAt(i / (len(colors) - 1), G.QColor(color))
        p.setPen(C.Qt.NoPen)
        p.setBrush(grad)
        p.drawRoundedRect(C.QRectF(46, 821, 300, 10), 4, 4)
        for i, v in enumerate(np.linspace(lo, hi, 5)):
            text(p, 13 + i * 75, 834, f"{v:g}", 15, MUTED, align="center", width=66)

    def frame(self, time):
        r = self.result
        i = min(len(r.rows) - 2, max(0, bisect.bisect_right(self.times, time) - 1))
        a, b = r.rows[i : i + 2]
        f = (time - a.time) / (b.time - a.time)
        angle = angle_at(a, b, time)
        rpm = -(a.rpm * (1 - f) + b.rpm * f)
        for old in list(self.cached):
            if old not in (i, i + 1):
                del self.cached[old]
        grid = self.main_view.grid
        start, end = self.volume(i), self.volume(i + 1)
        grid.point_data["field"][:] = start + np.float32(f) * (end - start)
        grid.GetPointData().GetScalars().Modified()
        grid.Modified()
        for view in (self.main_view, self.top_view):
            view.move_parts(time, angle)
            view.plot.render()
        self.image.fill(G.QColor(CANVAS))
        p = G.QPainter(self.image)
        try:
            p.setRenderHint(G.QPainter.Antialiasing)
            draw_plot(p, self.plot, 0, 0)
            draw_plot(p, self.top, 974, 78)
            if r.scene["rotor"]["builtin"]:
                # One fiducial avoids the ten-blade stroboscopic ambiguity.
                x, y, z = r.scene["rotor"]["pivot_mm"]
                radius = r.scene["rotor"]["radius_mm"] * 0.97
                renderer = self.top.renderer
                renderer.SetWorldPoint(x + radius * np.cos(angle), y + radius * np.sin(angle), z, 1)
                renderer.WorldToDisplay()
                dx, dy, _ = renderer.GetDisplayPoint()
                dot(p, CANVAS, 974 + dx, 358 - dy, 7.5)
                dot(p, AMBER, 974 + dx, 358 - dy, 5.0)
            line(p, LINE, LEFT, 0, LEFT, HEIGHT)
            text(p, 43, 29, r.scene["name"][:14], 33, bold=True)
            n = " × ".join(map(str, r.scene["grid"]["cells"]))
            text(p, 45, 81, "CANDLEFLOW    /    " + n, 16, MUTED)
            text(p, 592, 36, f"{time:05.2f}  s", 32, TEAL, bold=True, align="right", width=300)
            text(p, 978, 32, "转盘俯视", 20, bold=True)
            text(p, 1293, 100, "瞬时转速   /   rpm", 18, MUTED)
            text(p, 1289, 140, f"{abs(rpm):.2f}", 62, TEAL, bold=True, width=304)
            direction = "静止" if abs(rpm) < 0.005 else "顺时针" if rpm > 0 else "逆时针"
            text(p, 1293, 230, direction, 21)
            turns = abs(angle - r.rows[0].angle) / (2 * np.pi)
            text(p, 1293, 278, f"净转过  {turns:.2f}  圈", 18, MUTED)
            line(p, LINE, 978, 370, 1558, 370)
            heat = sum(source_at(source, time)[1] for source in r.scene["sources"])
            row = a if f < 0.5 else b
            info = [
                ("热功率  /  W", f"{heat:.2f}"),
                ("气动力矩  /  µN·m", f"{-row.torque * 1e6:+.3f}"),
                ("流速峰值  /  m/s", f"{row.speed:.3f}"),
            ]
            for x, (title, value) in zip((978, 1168, 1382), info, strict=True):
                text(p, x, 388, title, 16, MUTED)
                text(p, x, 422, value, 28, TEXT, bold=True)
            line(p, LINE, 978, 485, 1558, 485)
            self.graph(p, time, rpm)
            self.legend(p)
            line(p, TEAL, 0, HEIGHT - 2, WIDTH * time / self.times[-1], HEIGHT - 2, 4)
        finally:
            p.end()
        return np.frombuffer(self.image.bits(), dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)


def render(
    result,
    filename,
    field="rise",
    *,
    speed=1.0,
    fps=30,
    start=0.0,
    end=None,
    show_reference=None,
    cancel_file=None,
):
    import av

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = G.QGuiApplication.instance() or G.QGuiApplication(["CandleFlow"])
    # Qt's offscreen Windows platform has an empty system font database.
    if os.name == "nt" and "Microsoft YaHei UI" not in G.QFontDatabase.families():
        for name in ("msyh.ttc", "msyhbd.ttc"):
            G.QFontDatabase.addApplicationFont(str(Path(os.environ["WINDIR"]) / "Fonts" / name))
    if not G.QFontDatabase.families():
        raise RuntimeError("Qt 没有找到用于视频标注的字体")
    if len(result.rows) < 2:
        raise ValueError("至少需要两帧才能导出视频")
    end = result.rows[-1].time if end is None else end
    if not (0 <= start < end <= result.rows[-1].time and 0.01 <= speed <= 100 and 1 <= fps <= 120):
        raise ValueError("请检查视频时间范围、播放速度和帧率")
    if show_reference is None:
        show_reference = bool(result.scene.get("video_reference", False))
    count = max(2, math.ceil((end - start) * fps / speed - 1e-8))
    destination = Path(filename)
    if destination.suffix.lower() != ".mp4":
        raise ValueError("请选择 .mp4 文件")
    tmp = destination.with_suffix(f".{uuid.uuid4().hex}.part")
    movie = Movie(result, field, show_reference)
    try:
        with av.open(str(tmp), "w", format="mp4", options={"movflags": "+faststart"}) as output:
            stream = output.add_stream("libx264", rate=fps)
            stream.width, stream.height = WIDTH, HEIGHT
            stream.pix_fmt = "yuv420p"
            stream.thread_count = 6
            stream.options = {"preset": "fast", "crf": "18"}
            for i in range(count):
                t = start + (end - start) * i / (count - 1)
                if cancel_file is not None and cancel_file.is_file():
                    print("CANCELLED", flush=True)
                    return
                frame = av.VideoFrame.from_ndarray(movie.frame(t), format="rgb24")
                for packet in stream.encode(frame):
                    output.mux(packet)
                if i % 10 == 0 or i + 1 == count:
                    print("RENDER", i + 1, count, flush=True)
                    app.processEvents()
            for packet in stream.encode():
                output.mux(packet)
        tmp.replace(destination)
    finally:
        movie.close()
        tmp.unlink(missing_ok=True)
