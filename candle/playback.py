"""Playback inspector. Simulation time, not frame number, drives playback."""

import bisect
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from PySide6 import QtCore as C
from PySide6 import QtWidgets as W

from .case import ROOT
from .editor import Panel
from .results import angle_at, compare, reference, write_comparison
from .viewer import FIELDS
from .widgets import (
    ACCENT,
    AMBER,
    Choice,
    Curve,
    Numeric,
    Ramp,
    button,
    icon,
    label,
    layout,
    slider,
    strip,
)


class Playback(Panel):
    def __init__(self, host):
        super().__init__(host)
        self.result = None
        self.times = []
        self._row = 0
        self.comparison = None
        self.clock = C.QTimer(self)
        self.clock.setTimerType(C.Qt.PreciseTimer)
        self.clock.setInterval(16)
        self.clock.timeout.connect(self.tick)
        self.section("转盘运动", False)
        self.rpm = label("0.00 rpm", "readout")
        self.turns = label("0.00 圈", "subtle")
        self.add(strip(self.rpm, None, self.turns))
        self.graph = self.add(Curve())
        self.graph.seek.connect(self.seek_time)
        legend = label("●  模拟   /   rpm")
        legend.setStyleSheet(f"color:{ACCENT};font-size:12px")
        self.compare = W.QCheckBox("叠加视频整圈均值")
        self.compare.setStyleSheet(f"color:{AMBER};font-size:12px")
        self.compare.toggled.connect(self.refresh_curve)
        self.add(strip(legend, None, self.compare))
        self.sign = self.add(label("时间单位 s，曲线取俯视顺时针为正。", "hint", wrap=True))
        self.accuracy = self.add(label("", "value", wrap=True))
        self.stats = self.add(label("", "subtle", wrap=True))
        self.section("气流显示")
        modes = [
            ("volume", "体渲染"),
            ("slice", "切片"),
            ("iso", "等值面"),
            ("arrows", "速度箭头"),
            ("mesh", "仅模型"),
        ]
        self.mode = self.row("显示方式", Choice(modes, "volume", self.configure), width=85)
        self.field = self.row(
            "物理量",
            Choice([(f, name) for f, (name, _, _) in FIELDS.items()], "rise", self.configure),
            width=85,
        )
        self.legend = self.add(W.QWidget())
        scale_box = layout(self.legend, gap=3)
        self.ramp = Ramp()
        self.lo, self.hi = label("0", "subtle"), label("400 K", "subtle")
        scale_box.addWidget(self.ramp)
        scale_box.addWidget(strip(self.lo, None, self.hi))
        self.limit = Numeric(0, (0, 65000), 1, 2, self.configure)
        self.limit.setSpecialValueText("自动")
        limit_label = label("量程")
        limit_label.setFixedWidth(85)
        self.limit_row = self.add(strip(limit_label, (self.limit, 1)))
        self.opacity = slider(100, 200)
        self.opacity.valueChanged.connect(self.configure)
        self.alpha_row = self.add(strip(label("不透明度"), (self.opacity, 1)))
        self.axis = Choice([(0, "X"), (1, "Y"), (2, "Z")], 1, self.configure)
        self.axis.setFixedWidth(62)
        self.position = slider()
        self.position.valueChanged.connect(self.configure)
        self.coord = label("0 mm", "subtle")
        self.slice_row = self.add(strip(self.axis, (self.position, 1), self.coord))
        self.level = slider(25)
        self.level.valueChanged.connect(self.configure)
        self.iso_text = label("")
        self.iso_row = self.add(strip(label("等值"), (self.level, 1), self.iso_text))
        self.section("任务与导出")
        self.run_name = self.add(label("", "subtle", wrap=True))
        self.resume = self.add(button("从存档继续", host.resume_current, "play", color=ACCENT))
        self.add(button("将参数载入编辑器", host.edit_result, "new"))
        self.add(
            strip(
                (button("保存图像", host.screenshot, "camera"), 1), (button("导出 VTI", self.save_vti), 1)
            )
        )
        self.movie_button = button(
            "导出 MP4",
            self.save_movie,
            "play",
            color=ACCENT,
            tip="使用当前物理量、视频对照选项和播放速度生成体渲染视频",
        )
        self.add(strip((button("导出模型", self.save_mesh, "box"), 1), (self.movie_button, 1)))
        self.export_compare = self.add(button("导出转速对照 CSV", self.save_comparison))
        self.add(button("打开结果目录", host.reveal_result, "folder"))
        self.box.addStretch()
        self.prev = button("", lambda: self.seek(self._row - 1), "prev", style="quiet", tip="上一帧   ←")
        self.play = button("", self.toggle, "play", color=ACCENT, tip="播放 / 暂停   空格")
        self.next = button("", lambda: self.seek(self._row + 1), "next", style="quiet", tip="下一帧   →")
        self.time = label("0.0 / 0.0 s")
        self.timeline = slider(0, 0)
        self.timeline.sliderPressed.connect(self.stop)
        self.timeline.valueChanged.connect(self.show_frame)
        self.rate = Choice(
            [(v, f"{v:g} ×") for v in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)], 1.0, self.reset_origin
        )
        self.rate.setFixedWidth(94)
        self.bar = strip(
            self.prev,
            self.play,
            self.next,
            self.time,
            (self.timeline, 1),
            self.rate,
            name="bar",
            margins=(10, 8, 12, 8),
            gap=8,
        )
        self.bar.hide()

    @property
    def index(self):
        return self._row

    def attach(self, result, index=-1, *, reset=True):
        self.stop()
        self.result = result
        self._row = index % len(result.rows)
        self.host.view.set_scene(result.scene, result.assets, reset=reset, parts=result.parts)
        self.host.view.result = result
        self.run_name.setText(f"{result.scene['name']}   ·   {result.path.name}")
        self.compare.blockSignals(True)
        if reset:
            self.compare.setChecked(bool(result.scene.get("video_reference", False)))
        self.compare.blockSignals(False)
        self.refresh()
        self.configure()

    def refresh(self, live=False):
        self.times = [r.time for r in self.result.rows]
        if not self.times:
            return
        self.timeline.blockSignals(True)
        self.timeline.setRange(0, len(self.times) - 1)
        self._row = len(self.times) - 1 if live else min(len(self.times) - 1, self._row)
        self.timeline.setValue(self._row)
        self.timeline.blockSignals(False)
        self.refresh_curve()
        self.movie_button.setEnabled(not self.host.busy and len(self.times) > 1)
        self.resume.setEnabled(not self.host.busy and self.can_resume())
        finished = self.times[-1] >= self.result.target - 1e-7
        self.resume.setText("延长计算时间" if finished else "从存档继续")
        if live:
            self.show_frame(self._row)

    def can_resume(self):
        # The initial frame may have been written just before a power failure.
        # In this one case the worker can reconstruct its state from the inputs.
        return self.result is not None and (
            len(self.times) <= 1 or any(self.result.path.glob("restart_*.chk"))
        )

    def refresh_curve(self):
        if self.result is None:
            return
        self.graph.duration = max(self.result.target, self.times[-1] if self.times else 0)
        self.graph.model = [(r.time, -r.rpm) for r in self.result.rows]
        self.graph.measured = (
            [((a + b) / 2 - 6.4, v) for a, b, v in reference()] if self.compare.isChecked() else []
        )
        self.sign.setText(
            "点火后时间（s） · 俯视顺时针为正" if self.compare.isChecked() else "时间（s） · 俯视顺时针为正"
        )
        self.comparison = None
        self.accuracy.setVisible(self.compare.isChecked())
        if self.compare.isChecked():
            try:
                info, self.comparison = compare(self.result.rows)
                self.accuracy.setText(
                    f"{info['intervals']} 个整圈区间   ·   平均绝对误差 {info['mae_rpm']:.2f} rpm\n"
                    f"末圈   模拟 {info['last_rpm']:.2f}   /   视频 {info['last_measured_rpm']:.2f} rpm"
                )
            except ValueError:
                self.accuracy.setText("覆盖视频第一个完整转动区间后显示误差")
        self.export_compare.setVisible(self.comparison is not None)
        self.graph.update()

    def configure(self, *_):
        if self.result is None:
            return
        view = self.host.view
        mode = self.mode.currentData()
        field = "speed" if mode == "arrows" else self.field.currentData()
        if field != view.field:
            self.limit.blockSignals(True)
            self.limit.setValue(0)
            self.limit.setSingleStep(0.1 if field in ("speed", "vertical") else 10)
            self.limit.blockSignals(False)
        view.mode, view.field = mode, field
        view.axis, view.fraction = self.axis.currentData(), self.position.value() / 100
        view.opacity, view.isovalue = self.opacity.value() / 100, self.level.value() / 100
        view.limit = self.limit.value()
        self.field.setEnabled(mode not in ("arrows", "mesh"))
        self.legend.setVisible(mode not in ("iso", "mesh"))
        self.limit_row.setVisible(mode != "mesh")
        self.slice_row.setVisible(mode in ("slice", "arrows"))
        self.iso_row.setVisible(mode == "iso")
        self.alpha_row.setVisible(mode in ("slice", "volume", "iso"))
        if mode == "arrows":
            self.field.blockSignals(True)
            self.field.setCurrentIndex(self.field.findData("speed"))
            self.field.blockSignals(False)
        unit, colors = FIELDS[field][1:]
        self.ramp.colors = colors
        self.ramp.update()
        lo, hi = view.scale()
        self.lo.setText(f"{lo:g} {unit}")
        self.hi.setText(f"{hi:g} {unit}")
        self.iso_text.setText(f"{lo + (hi - lo) * view.isovalue:.2f} {unit}")
        ix = round((self.result.dims[view.axis] - 1) * view.fraction)
        pos = self.result.origin[view.axis] + ix * self.result.spacing
        self.coord.setText(f"{pos:.2f} mm")
        if view.result is not None and self.times:
            self.show_frame(self._row)

    def show_frame(self, index):
        if not self.times or self.host.view.result is None:
            return
        try:
            self._row = max(0, min(index, len(self.times) - 1))
            self.host.view.frame(self._row)
        except Exception as exc:
            self.stop()
            self.host.status(f"帧读取失败  {exc}", warning=True)
            return
        r = self.result.rows[self._row]
        direction = "顺时针" if r.rpm < -0.005 else ("逆时针" if r.rpm > 0.005 else "静止")
        self.time.setText(f"{r.time:.2f}  /  {self.times[-1]:.2f} s")
        self.rpm.setText(f"{abs(r.rpm):.2f} rpm")
        turns = abs(r.angle - self.result.rows[0].angle) / (2 * np.pi)
        self.turns.setText(f"{direction}    {turns:.2f} 圈")
        self.stats.setText(
            f"顺时针力矩 {-r.torque * 1e6:+.3f} µN·m   ·   峰值 {r.speed:.3f} m/s\n"
            f"帧温升峰值 {r.peak:.1f} K   ·   散度 RMS {r.divergence:.2g} s⁻¹"
        )
        self.graph.time = r.time
        self.graph.update()

    def reset_origin(self, *_):
        if self.times:
            self._base = self.times[self._row]
            self._start = time.perf_counter()

    def seek(self, target):
        self.stop()
        self.timeline.setValue(target)

    def seek_time(self, t):
        if not self.times:
            return
        i = min(bisect.bisect_left(self.times, t), len(self.times) - 1)
        self.seek(i - 1 if i and t - self.times[i - 1] < self.times[i] - t else i)

    def toggle(self):
        if self.clock.isActive():
            self.stop()
        elif len(self.times) > 1:
            if self._row >= len(self.times) - 1:
                self.timeline.setValue(0)
            self.reset_origin()
            self.play.setIcon(icon("pause", ACCENT))
            self.clock.start()

    def stop(self):
        if self.clock.isActive() and self.host.view.result is self.result and self.times:
            row = self.result.rows[self._row]
            self.host.view.move_parts(row.time, row.angle)
            self.host.plot.render()
        self.clock.stop()
        self.play.setIcon(icon("play", ACCENT))

    def tick(self):
        t = self._base + (time.perf_counter() - self._start) * self.rate.currentData()
        self.timeline.setValue(bisect.bisect_right(self.times, t) - 1)
        if t >= self.times[-1]:
            self.stop()
        elif self.clock.isActive() and self.host.view.result is self.result:
            # Keep the rotor smooth between saved volumes. Field data and
            # readouts remain at the selected sample for inspection.
            a, b = self.result.rows[self._row : self._row + 2]
            self.host.view.move_parts(t, angle_at(a, b, t))
            self.host.plot.render()

    def save_comparison(self):
        default = self.result.path / "comparison.csv"
        path, _ = W.QFileDialog.getSaveFileName(self, "导出整圈转速", str(default), "CSV (*.csv)")
        if path and self.comparison is not None:
            try:
                write_comparison(path, self.comparison)
                self.host.status(f"已导出 {path}")
            except (OSError, ValueError) as exc:
                self.host.error("导出失败", exc)

    def save_vti(self):
        default = self.result.path / f"field-{self.index:05d}.vti"
        path, _ = W.QFileDialog.getSaveFileName(self, "导出当前帧", str(default), "VTK ImageData (*.vti)")
        if path:
            try:
                self.result.vtk(self.index).save(path)
                self.host.status(f"已导出 {path}")
            except Exception as exc:
                self.host.error("导出失败", exc)

    def save_mesh(self):
        choices = {"全部模型": "all", "转动体": "rotor", "固定体": "fixed", "参考模型": "guide"}
        selected, ok = W.QInputDialog.getItem(
            self, "导出当前帧模型", "选择部件（坐标单位为 mm）", list(choices), 0, False
        )
        if not ok:
            return
        role = choices[selected]
        default = self.result.path / f"{role}-{self.index:05d}.stl"
        path, _ = W.QFileDialog.getSaveFileName(
            self, "导出三角模型", str(default), "STL (*.stl);;VTK PolyData (*.vtp)"
        )
        if path:
            try:
                self.result.geometry(self.index, role).save(path)
                self.host.status(f"已导出 {path}")
            except Exception as exc:
                self.host.error("导出失败", exc)

    def save_movie(self):
        self.stop()
        speed = self.rate.currentData()
        field = self.host.view.field
        title = f"导出体渲染视频  ·  {FIELDS[field][0]}  ·  {speed:g} ×"
        path, _ = W.QFileDialog.getSaveFileName(
            self, title, str(self.result.path / "preview.mp4"), "MP4 (*.mp4)"
        )
        if path:
            self.render_movie(Path(path), speed, field)

    def render_movie(self, path, speed, field):
        # Isolate VTK contexts and the encoder from the interactive renderer.
        flag = self.result.path / f"cancel-{uuid.uuid4().hex}"
        args = [
            "-X",
            "utf8",
            "-m",
            "candle",
            "movie",
            str(self.result.path.resolve()),
            str(path.resolve()),
            "--field",
            field,
            "--speed",
            str(speed),
            "--cancel-file",
            str(flag.resolve()),
            "--reference" if self.compare.isChecked() else "--no-reference",
        ]
        dialog = W.QProgressDialog("正在准备视频…", "取消导出", 0, 0, self.host)
        dialog.setWindowTitle("导出 MP4")
        dialog.setMinimumWidth(390)
        dialog.setAutoReset(False)
        dialog.setAutoClose(False)
        dialog.setMinimumDuration(0)
        process = C.QProcess(dialog)
        process.setWorkingDirectory(str(ROOT))
        process.setProcessChannelMode(C.QProcess.MergedChannels)
        log = []

        def read():
            while process.canReadLine():
                line = bytes(process.readLine()).decode("utf-8", "replace").strip()
                if line.startswith("RENDER "):
                    _, done, total = line.split()
                    dialog.setRange(0, int(total))
                    dialog.setValue(int(done))
                    dialog.setLabelText(f"正在渲染    {done} / {total} 帧")
                else:
                    log.append(line)

        process.readyReadStandardOutput.connect(read)
        process.finished.connect(dialog.accept)
        process.errorOccurred.connect(dialog.reject)
        process.start(sys.executable, args)
        code = dialog.exec()
        if process.state() != C.QProcess.NotRunning:
            flag.touch()
            if not process.waitForFinished(10000):
                process.kill()
                process.waitForFinished()
        read()
        flag.unlink(missing_ok=True)
        dialog.deleteLater()
        if "CANCELLED" in log or (code == W.QDialog.Rejected and process.exitCode() == 0):
            self.host.status("已取消导出")
        elif process.exitCode() or process.exitStatus() != C.QProcess.NormalExit or not path.exists():
            self.host.error("视频导出失败", "\n".join(log[-6:]) or process.errorString())
        else:
            self.host.status(f"已导出 {path}")
