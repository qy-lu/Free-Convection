"""CandleFlow desktop editor, job controller and 3D playback."""

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W
from pyvistaqt import QtInteractor

from .case import DEFAULT_OUTPUT, ROOT, example, load_scene, prepare, save_scene
from .editor import Environment, Objects, Settings
from .playback import Playback
from .results import Result, last_time, target_time
from .runner import command
from .viewer import View, rotation
from .widgets import ACCENT, AMBER, STYLE, button, divider, icon, label, layout, strip


class Builder(C.QThread):
    ready = C.Signal(str)
    failed = C.Signal(str)

    def __init__(self, scene, assets, output, parent):
        super().__init__(parent)
        # Imported triangle arrays are immutable. Retain the original arrays
        # while edits to the working scene can proceed independently.
        self.snapshot = copy.deepcopy(scene), dict(assets), output

    def run(self):
        try:
            job = prepare(*self.snapshot)
            self.ready.emit(str(job))
        except Exception as exc:
            self.failed.emit(str(exc))


class Jobs(W.QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("任务记录")
        self.resize(760, 490)
        self.folder = parent.output
        self.job = None
        box = layout(self, margins=18, gap=12)
        box.addWidget(label("本机计算记录", "section"))
        box.addWidget(label(str(self.folder), "subtle", wrap=True))
        self.table = W.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["任务", "创建时间", "进度 / s", "网格", "状态"])
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(W.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, W.QHeaderView.Stretch)
        self.table.doubleClicked.connect(self.select)
        box.addWidget(self.table)
        box.addWidget(label("可从回放面板继续中断的任务，或以原参数新建计算。", "hint", wrap=True))
        box.addWidget(
            strip(
                button("浏览其他目录", self.browse, "folder"),
                None,
                button("取消", self.reject, style="quiet"),
                button("打开任务", self.select, style="primary"),
            )
        )
        self.paths = []
        self.fill()

    def fill(self):
        for path in sorted(self.folder.glob("*/job.json"), reverse=True):
            try:
                info = json.loads(path.read_text(encoding="utf-8"))
                folder = path.parent
                last = last_time(folder)
                total = target_time(folder, info["duration_s"])
                if last >= total - 1e-7:
                    status = "已完成"
                elif (folder / "solver.pid").exists() and time.time() - (
                    folder / "solver.pid"
                ).stat().st_mtime < 15:
                    status = "计算中"
                elif any(folder.glob("restart_*.chk")):
                    status = "可续算"
                else:
                    status = "已准备"
                stamp = info["created"]
                stamp = (
                    f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}  {stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}"
                )
                n = " × ".join(map(str, info.get("cells", []))) or "—"
                items = [info["name"], stamp, f"{last:.2f} / {max(total, last):g}", n, status]
            except (OSError, ValueError, KeyError, IndexError, TypeError):
                continue
            row = len(self.paths)
            self.paths.append(folder)
            self.table.insertRow(row)
            for j, text in enumerate(items):
                item = W.QTableWidgetItem(text)
                item.setToolTip(str(folder))
                if j == 4:
                    item.setForeground(G.QColor(ACCENT if status == "已完成" else AMBER))
                self.table.setItem(row, j, item)
        if self.paths:
            self.table.selectRow(0)

    def browse(self):
        path = W.QFileDialog.getExistingDirectory(
            self, "选择包含 scene.candle 的任务目录", str(self.folder)
        )
        if path:
            self.job = Path(path)
            self.accept()

    def select(self, *_):
        if self.table.currentRow() >= 0:
            self.job = self.paths[self.table.currentRow()]
            self.accept()


class Studio(W.QMainWindow):
    def __init__(self, scene_path=None, job=None):
        super().__init__()
        self.setWindowTitle("烛流   ·   CandleFlow")
        self.setWindowIcon(icon("logo", size=48))
        self.setMinimumSize(1024, 670)
        self.resize(1460, 910)
        self.output = DEFAULT_OUTPUT
        self.device = "cuda"
        self.proc = self.builder = self.active_job = self.live = self.result = None
        self.busy = self.pausing = self.close_after = self.dirty = False
        self.place_vector = None
        self.press_point = None
        self.last_camera = "perspective"
        self.scene, self.assets = load_scene(scene_path or job) if scene_path or job else (example(), {})
        if job is not None:
            self.output = Path(job).resolve().parent
        self._paint = C.QTimer(self)
        self._paint.setSingleShot(True)
        self._paint.timeout.connect(self.repaint_scene)
        self._progress = C.QTimer(self)
        self._progress.setInterval(450)
        self._progress.timeout.connect(self.monitor)
        root = W.QWidget()
        root.setObjectName("window")
        self.setCentralWidget(root)
        page = layout(root, gap=0)
        page.addWidget(self.header())
        split = W.QSplitter(C.Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(1)
        page.addWidget(split, 1)
        self.tabs = W.QTabWidget()
        self.tabs.setMinimumWidth(330)
        self.tabs.setMaximumWidth(550)
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setExpanding(True)
        split.addWidget(self.tabs)
        viewport = W.QWidget()
        stage = layout(viewport, gap=0)
        split.addWidget(viewport)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([366, 1090])
        stage.addWidget(self.toolbar())
        self.plot = QtInteractor(viewport, auto_update=False, multi_samples=4, off_screen=False)
        stage.addWidget(self.plot.interactor, 1)
        self.view = View(self.plot)
        self.objects = Objects(self)
        self.environment = Environment(self)
        self.settings = Settings(self)
        self.playback = Playback(self)
        for tab, text in [
            (self.objects, "场景"),
            (self.environment, "环境"),
            (self.settings, "计算"),
            (self.playback, "回放"),
        ]:
            self.tabs.addTab(tab, text)
        self.tabs.setTabEnabled(3, False)
        stage.addWidget(self.playback.bar)
        self.msg = label("", "subtle")
        self.msg.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.progress = W.QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFixedSize(155, 6)
        self.progress.setTextVisible(False)
        self.progress.hide()
        self.grid_info = label("", "subtle")
        page.addWidget(
            strip((self.msg, 1), self.progress, self.grid_info, name="bar", margins=(15, 8, 15, 8), gap=16)
        )
        self.tabs.currentChanged.connect(self.switch_tab)
        self.plot.interactor.installEventFilter(self)
        self.init_scene()
        self.shortcuts, self.playback_keys = [], []
        for key, fn in [
            ("Ctrl+S", self.save),
            ("Ctrl+O", self.load),
            ("Ctrl+N", self.fresh),
            ("Ctrl+Return", self.submit_or_pause),
            ("Esc", self.cancel_placement),
            ("Space", self.playback.toggle),
            ("Left", lambda: self.playback.seek(self.playback.index - 1)),
            ("Right", lambda: self.playback.seek(self.playback.index + 1)),
        ]:
            shortcut = G.QShortcut(G.QKeySequence(key), self)
            shortcut.activated.connect(fn)
            self.shortcuts.append(shortcut)
            if key in ("Space", "Left", "Right"):
                shortcut.setEnabled(False)
                self.playback_keys.append(shortcut)
        self.resize_to_screen()
        if job is not None:
            self.open_job(job)
        C.QTimer.singleShot(100, lambda: self.camera("perspective"))

    def resize_to_screen(self):
        s = self.screen().availableGeometry()
        self.resize(min(1460, int(s.width() * 0.93)), min(930, int(s.height() * 0.91)))

    def header(self):
        logo = W.QLabel()
        logo.setPixmap(icon("logo", size=34).pixmap(34, 34))
        brand = label("烛流", "title")
        name = label("CANDLEFLOW", "wordmark")
        self.start_button = button(
            "运行模拟",
            self.submit_or_pause,
            "play",
            "primary",
            "#092723",
            tip="提交当前场景   Ctrl + Enter",
        )
        self.recent = button("任务记录", self.history, "history")
        head = strip(
            logo,
            brand,
            name,
            divider(True),
            button("新建", self.fresh, "new", "quiet", tip="新建场景   Ctrl + N"),
            button("打开", self.load, "folder", "quiet", tip="打开场景   Ctrl + O"),
            button("保存", self.save, "save", "quiet", tip="保存可编辑场景   Ctrl + S"),
            None,
            self.recent,
            self.start_button,
            name="header",
            margins=(16, 10, 14, 10),
            gap=10,
        )
        return head

    def toolbar(self):
        self.cam_buttons = {}
        for key, text in [
            ("perspective", "立体"),
            ("front", "正视"),
            ("top", "俯视"),
            ("side", "侧视"),
            ("domain", "全域"),
        ]:
            self.cam_buttons[key] = button(text, lambda _, k=key: self.camera(k), check=True)
        self.toggles = {}
        for key, text in [
            ("show_domain", "边框"),
            ("show_mesh", "模型"),
            ("wire", "网格线"),
            ("show_sources", "热源"),
        ]:
            btn = button(text, lambda on, k=key: self.toggle(k, on), check=True)
            btn.setChecked(key != "wire")
            self.toggles[key] = btn
        return strip(
            *self.cam_buttons.values(),
            None,
            *self.toggles.values(),
            divider(True),
            button("", self.screenshot, "camera", tip="保存 3D 视图"),
            name="toolbar",
            margins=(10, 5, 10, 5),
            gap=3,
        )

    def camera(self, mode):
        self.last_camera = mode
        for k, b in self.cam_buttons.items():
            b.setChecked(k == mode)
        self.view.camera(mode)

    def toggle(self, key, on):
        setattr(self.view, key, on)
        self.view.visibility()
        if self.view.result is not None:
            self.view.frame(self.playback.index)
        else:
            self.view.move_parts(0, np.deg2rad(self.scene["rotor"]["initial_deg"]))
            self.plot.render()

    def status(self, text, warning=False):
        self.msg.setStyleSheet("color:" + (AMBER if warning else "#a9c0d5"))
        self.msg.setText(text)
        self.msg.setToolTip(text)

    def error(self, where, exc):
        self.status(str(exc).splitlines()[0] if str(exc) else where, True)
        W.QMessageBox.warning(self, where, str(exc)[:1000])

    def init_scene(self):
        self._paint.stop()
        self.tabs.setCurrentIndex(0)
        self.dirty = False
        self.environment.refresh()
        self.settings.refresh()
        self.view.set_scene(self.scene, self.assets)
        self.objects.refresh()
        self.refresh_size()
        self.status("拖动旋转，滚轮缩放，按住中键平移。选择左侧对象可编辑参数。")
        self.setWindowTitle(f"{self.scene['name']}   ·   CandleFlow")

    def refresh_size(self):
        scene = self.result.scene if self.tabs.currentIndex() == 3 and self.result else self.scene
        n, h = scene["grid"]["cells"], scene["grid"]["spacing_mm"]
        self.grid_info.setText(f"{' × '.join(map(str, n))}    ·    Δx {h:.3g} mm")
        self.environment.refresh_size()
        self.settings.refresh_estimate()

    def changed(self, draw=False):
        self.dirty = True
        self.setWindowTitle(f"{self.scene['name']} *   ·   CandleFlow")
        self.refresh_size()
        if draw:
            self._paint.start(75)

    def repaint_scene(self):
        if self.tabs.currentIndex() != 3:
            try:
                self.view.set_scene(self.scene, self.assets, reset=False)
                for mesh in self.scene["meshes"]:
                    if mesh["id"] == self.objects.key:
                        self.objects.refresh_mesh_size(mesh)
                self.selection_changed()
            except Exception as exc:
                self.status(str(exc), True)

    def selection_changed(self):
        if self.view.result is None and self.tabs.currentIndex() == 0:
            key = getattr(self.objects, "key", None)
            if isinstance(key, int) and key >= len(self.scene["sources"]):
                return
            self.view.select(key)

    def switch_tab(self, index):
        self.cancel_placement()
        self._paint.stop()
        self.playback.bar.setVisible(index == 3)
        for shortcut in self.playback_keys:
            shortcut.setEnabled(index == 3)
        if not self.busy:
            self.update_submit_button()
        if index == 3 and self.result:
            saved = self.playback.result is self.result
            row = self.playback.index if saved else -1
            self.playback.attach(self.result, row, reset=not saved)
            self.status(f"回放    {self.result.path}")
        else:
            self.playback.stop()
            self.repaint_scene()
            if index != 0:
                self.view.select(None)
            if not self.busy:
                self.status("草稿   ·   修改参数不会改变已有计算记录")
        self.refresh_size()

    def arm_placement(self, vec):
        self.place_vector = vec
        if vec is not None:
            self.plot.interactor.setCursor(C.Qt.CrossCursor)
            self.status("单击视口放置对象，Esc 取消。俯视或立体调 X / Y，正视调 X / Z，侧视调 Y / Z。")
        else:
            self.cancel_placement()

    def cancel_placement(self):
        self.place_vector = None
        if hasattr(self, "objects") and hasattr(self.objects, "place"):
            try:
                self.objects.place.setChecked(False)
            except RuntimeError:
                pass
        if hasattr(self, "plot"):
            self.plot.interactor.unsetCursor()
        if hasattr(self, "msg") and not self.busy:
            self.status("拖动旋转，滚轮缩放，按住中键平移。")

    def eventFilter(self, obj, event):
        if obj is self.plot.interactor and self.tabs.currentIndex() == 0:
            if event.type() == C.QEvent.MouseButtonPress and event.button() == C.Qt.LeftButton:
                if self.place_vector is not None:
                    self.press_point = None
                    self.place_at(event.position())
                    return True
                self.press_point = event.position()
            elif event.type() == C.QEvent.MouseButtonRelease and event.button() == C.Qt.LeftButton:
                start, self.press_point = self.press_point, None
                if start is not None and (event.position() - start).manhattanLength() < 3:
                    key = self.view.pick(*self.display_point(event.position()))
                    if key in self.objects.keys:
                        self.objects.list.setCurrentRow(self.objects.keys.index(key))
                        self.objects.verticalScrollBar().setValue(0)
        return super().eventFilter(obj, event)

    def display_point(self, pos):
        width, height = self.plot.render_window.GetSize()
        x = pos.x() * width / max(1, self.plot.interactor.width())
        y = height - 1 - pos.y() * height / max(1, self.plot.interactor.height())
        return x, y

    def place_at(self, pos):
        renderer = self.plot.renderer
        x, y = self.display_point(pos)

        def unproject(z):
            renderer.SetDisplayPoint(x, y, z)
            renderer.DisplayToWorld()
            point = np.array(renderer.GetWorldPoint())
            return point[:3] / point[3]

        p = unproject(0)
        ray = unproject(1) - p
        axis = {"front": 1, "side": 0}.get(self.last_camera, 2)
        if abs(ray[axis]) < 1e-7:
            self.status("当前方向与放置平面平行，请切换正视或俯视。", True)
            return
        world = np.eye(4)
        if any(m["role"] == "rotor" and m["id"] == self.objects.key for m in self.scene["meshes"]):
            rotor = self.scene["rotor"]
            world = rotation(rotor["pivot_mm"], np.deg2rad(rotor["initial_deg"]))
        current = world @ [*self.place_vector, 1]
        new = p + ray * ((current[axis] - p[axis]) / ray[axis])
        local = np.linalg.solve(world, [*new, 1])
        self.place_vector[:] = np.round(local[:3], 3).tolist()
        self.cancel_placement()
        self.objects.properties(self.objects.list.currentRow())
        self.changed(True)
        self.status("已定位到   " + "，".join(f"{x:.2f}" for x in new) + " mm")

    def confirm_replace(self):
        if not self.dirty:
            return True
        answer = W.QMessageBox.question(
            self,
            "切换场景",
            "当前草稿有修改，要先保存吗？",
            W.QMessageBox.Save | W.QMessageBox.Discard | W.QMessageBox.Cancel,
            W.QMessageBox.Save,
        )
        return answer == W.QMessageBox.Discard or (answer == W.QMessageBox.Save and self.save())

    def fresh(self):
        menu = W.QMenu(self)
        preset = menu.addAction("走马灯  ·  视频工况")
        menu.addAction("走马灯  ·  静止起转")
        blank = menu.addAction("空白计算域")
        choice = menu.exec(G.QCursor.pos())
        if not choice or not self.confirm_replace():
            return
        self.scene, self.assets = example(), {}
        if choice != preset:
            self.scene["video_reference"] = False
            self.scene["rotor"]["initial_rpm"] = 0
            self.scene["sources"][0]["profile"] = [[0, 1, 0, 0, 0]]
            self.scene["name"] = "静止起转"
        if choice == blank:
            self.scene["stand"] = False
            self.scene["rotor"]["builtin"] = False
            self.scene["sources"] = []
            self.scene["name"] = "新场景"
        self.init_scene()
        self.camera("domain" if choice == blank else "perspective")

    def load(self):
        path, _ = W.QFileDialog.getOpenFileName(self, "打开场景", "", "场景 (*.candle *.json)")
        if path and self.confirm_replace():
            try:
                scene, assets = load_scene(path)
                self.scene, self.assets = scene, assets
                self.init_scene()
            except Exception as exc:
                self.error("无法打开场景", exc)

    def save(self):
        path, _ = W.QFileDialog.getSaveFileName(
            self, "保存可编辑草稿", f"{self.scene['name']}.candle", "场景 (*.candle)"
        )
        if path:
            try:
                out = Path(path)
                save_scene(out, self.scene, self.assets)
                self.dirty = False
                self.setWindowTitle(f"{self.scene['name']}   ·   CandleFlow")
                self.status(f"已保存 {out}")
                return True
            except Exception as exc:
                self.error("保存失败", exc)
        return False

    def screenshot(self):
        parent = self.result.path if self.tabs.currentIndex() == 3 and self.result else self.output
        parent.mkdir(exist_ok=True, parents=True)
        path, _ = W.QFileDialog.getSaveFileName(
            self, "保存 3D 视图", str(parent / "view.png"), "PNG 图像 (*.png)"
        )
        if path:
            try:
                self.plot.screenshot(path, scale=2)
                self.status(f"已保存 {path}")
            except Exception as exc:
                self.error("截图失败", exc)

    def set_device(self, value):
        self.device = value

    def choose_output(self):
        path = W.QFileDialog.getExistingDirectory(self, "新任务保存位置", str(self.output))
        if path:
            self.output = Path(path)
            self.settings.path_label.setText(path)

    def history(self):
        dlg = Jobs(self)
        if dlg.exec() and dlg.job:
            self.open_job(dlg.job)

    def edit_result(self):
        if self.result and self.confirm_replace():
            self.scene, self.assets = copy.deepcopy(self.result.scene), dict(self.result.assets)
            self.init_scene()
            self.status("已载入此任务的场景。提交后会生成新记录。")

    def reveal_result(self):
        if self.result:
            G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(self.result.path)))

    def open_job(self, path):
        try:
            result = Result(path)
            if not result.rows:
                if (
                    not self.busy
                    and W.QMessageBox.question(
                        self, "准备好的任务", "此任务尚未输出第一帧。现在开始计算吗？"
                    )
                    == W.QMessageBox.Yes
                ):
                    self.set_busy(True)
                    self.launch(result.path, resume=True)
                return
            self.result = result
            self.tabs.setTabEnabled(3, True)
            if self.tabs.currentIndex() != 3:
                self.tabs.setCurrentIndex(3)
            else:
                self.switch_tab(3)
        except Exception as exc:
            self.error("无法打开任务", exc)

    def update_submit_button(self):
        if self.busy:
            text, glyph, tip = "存档并暂停", "pause", "保存并暂停当前计算"
        elif self.tabs.currentIndex() == 3:
            text, glyph, tip = "返回草稿", "new", "返回计算设置，不改变此任务"
        else:
            text, glyph, tip = "运行模拟", "play", "提交当前场景   Ctrl + Enter"
        self.start_button.setText(text)
        self.start_button.setToolTip(tip)
        self.start_button.setIcon(icon(glyph, "#092723", size=17))
        self.start_button.setProperty("running", self.busy)
        style = self.start_button.style()
        style.unpolish(self.start_button)
        style.polish(self.start_button)

    def set_busy(self, busy):
        self.busy = busy
        self.pausing = False
        self.start_button.setEnabled(True)
        self.update_submit_button()
        self.progress.setVisible(busy)
        self.recent.setEnabled(not busy)
        self.playback.resume.setEnabled(not busy and self.playback.can_resume())
        self.playback.movie_button.setEnabled(not busy and len(self.playback.times) > 1)
        if busy:
            self.progress.setRange(0, 0)

    def submit_or_pause(self):
        if self.busy:
            self.pause()
            return
        self.playback.stop()
        if self.tabs.currentIndex() == 3:
            # Returning to the editor makes it explicit which draft is run.
            self.tabs.setCurrentIndex(2)
            self.status("即将提交左侧草稿。若要复用已有任务，请在回放面板载入参数。")
            return
        self.set_busy(True)
        self.active_job = self.live = None
        self.status("正在检查模型并采样三角曲面…")
        self.builder = Builder(self.scene, self.assets, self.output, self)
        self.builder.ready.connect(self.prepared)
        self.builder.failed.connect(self.build_failed)
        self.builder.finished.connect(self.builder.deleteLater)
        self.builder.start()

    def prepared(self, path):
        self.launch(Path(path))

    def build_failed(self, message):
        self.set_busy(False)
        self.error("场景检查未通过", message)
        if self.close_after:
            self.close_after = False
            self.close()

    def resume_current(self):
        if self.busy or not self.result:
            return
        until = None
        last = self.result.rows[-1].time
        if last >= self.result.target - 1e-7:
            until, ok = W.QInputDialog.getDouble(
                self, "延长计算", "新的结束时间（s）", last + 10, last + 0.001, 1e6, 3
            )
            if not ok:
                return
        self.playback.stop()
        self.set_busy(True)
        self.launch(self.result.path, resume=True, until=until)

    def launch(self, path, resume=False, until=None):
        self.active_job = path
        self.live = None
        self.last_error = ""
        self.started = time.perf_counter()
        self.last_output = ""
        self.end_kind = ""
        self.ready_for_preview = False
        try:
            info = json.loads((path / "job.json").read_text(encoding="utf-8"))
            self.until = until or target_time(path, info["duration_s"])
            cmd = command(path, resume=resume, cpu=self.device == "cpu", until=until)
            if resume:
                (path / "pause.request").unlink(missing_ok=True)
            if self.pausing:
                (path / "pause.request").touch()
            self.log = (path / "compute.log").open("a", encoding="utf-8")
        except Exception as exc:
            self.set_busy(False)
            self.error("启动失败", exc)
            return
        self.proc = C.QProcess(self)
        self.proc.setWorkingDirectory(str(ROOT))
        self.proc.setProcessChannelMode(C.QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.read_stdout)
        self.proc.finished.connect(self.finished)
        self.proc.errorOccurred.connect(self.process_error)
        self.proc.start(cmd[0], cmd[1:])
        self._progress.start()
        self.status("正在启动本机 Julia 求解器…   首次运行需要编译内核")

    def process_error(self, code):
        if code == C.QProcess.FailedToStart:
            self.last_error = self.proc.errorString()
            self.finished(-1)

    def read_stdout(self):
        self.last_output += bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
        lines = self.last_output.split("\n")
        self.last_output = lines.pop()
        for line in lines:
            line = line.strip()
            self.log.write(line + "\n")
            if line.startswith("DEVICE "):
                self.status("已连接  " + line[7:] + "   ·   正在准备网格与初始场")
            elif line.startswith("FRAME "):
                self.ready_for_preview = True
            elif line.startswith("RESUMED "):
                self.status("已从上次完整存档恢复计算")
            elif line in ("PAUSED", "COMPLETE"):
                self.end_kind = line
            elif "ERROR:" in line:
                self.last_error = line[:420]
        self.log.flush()

    def monitor(self):
        if not self.ready_for_preview or not self.active_job:
            return
        try:
            previous = len(self.live.rows) if self.live is not None else 0
            if self.live is None:
                self.live = Result(self.active_job)
            else:
                self.live.refresh()
            if not self.live.rows:
                return
            row = self.live.rows[-1]
            if self.result is not self.live:
                self.result = self.live
                self.tabs.setTabEnabled(3, True)
                if self.tabs.currentIndex() != 3:
                    self.tabs.setCurrentIndex(3)
                else:
                    self.switch_tab(3)
            elif self.tabs.currentIndex() == 3 and len(self.live.rows) != previous:
                # Don't drag a scrubber away from someone inspecting a frame.
                follow = (
                    not self.playback.clock.isActive()
                    and self.playback.index >= len(self.playback.times) - 1
                )
                self.playback.refresh(live=follow)
            self.progress.setRange(0, 1000)
            self.progress.setValue(min(1000, round(row.time / self.until * 1000)))
            if self.pausing:
                self.status("等待当前批次结束并保存完整计算状态…")
            else:
                self.status(
                    f"计算中    {row.time:.2f} / {self.until:g} s    ·    "
                    f"{row.step:,} 步    ·    Δt {row.dt * 1000:.3f} ms    ·    "
                    f"已用 {time.perf_counter() - self.started:.0f} s"
                )
        except (ValueError, OSError) as exc:
            self.status(f"正在等待完整帧   {exc}", True)

    def pause(self):
        if self.pausing:
            return
        self.pausing = True
        self.start_button.setText("正在存档…")
        self.start_button.setEnabled(False)
        if self.active_job:
            (self.active_job / "pause.request").touch()
        self.status("正在请求安全暂停…")

    def finished(self, code, *_):
        if not self.busy:
            return
        self.read_stdout()
        self.log.write(self.last_output)
        self.log.close()
        self._progress.stop()
        self.monitor()
        self.set_busy(False)
        path = self.active_job
        self.active_job = None
        self.proc.deleteLater()
        self.proc = None
        if code or self.end_kind not in ("PAUSED", "COMPLETE"):
            self.error("求解器异常退出", f"{self.last_error or '请检查计算日志'}\n\n{path / 'compute.log'}")
        elif self.live and self.live.rows:
            self.result = self.live
            end = self.result.rows[-1]
            if self.tabs.currentIndex() == 3:
                self.playback.refresh()
                self.playback.seek(len(self.result.rows) - 1)
            result = "已存档，可继续运行" if self.end_kind == "PAUSED" else "计算完成"
            self.status(
                f"{result}    ·    {end.step:,} 步    ·    计算用时 {end.wall:.1f} s    ·    {path}"
            )
        if self.close_after:
            self.close_after = False
            self.close()

    def closeEvent(self, event):
        if self.busy:
            event.ignore()
            self.close_after = True
            self.pause()
            return
        if not self.confirm_replace():
            event.ignore()
            return
        self.playback.stop()
        self._paint.stop()
        self._progress.stop()
        self.plot.close()
        event.accept()


def application():
    app = W.QApplication.instance() or W.QApplication(sys.argv[:1])
    app.setApplicationName("CandleFlow")
    app.setFont(G.QFont("Microsoft YaHei UI", 10))
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    return app


def main_window(scene_path=None, job=None):
    app = application()
    win = Studio(scene_path, job)
    win.show()
    return app.exec()
