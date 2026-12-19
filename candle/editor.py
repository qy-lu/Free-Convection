"""Scene, boundary, and run inspectors."""

import copy
import uuid
from pathlib import Path

import numpy as np
from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from .case import estimated_bytes, profile_rows
from .geometry import import_mesh
from .widgets import (
    ACCENT,
    AMBER,
    Choice,
    Numeric,
    button,
    clear,
    divider,
    icon,
    label,
    layout,
    strip,
)


class Panel(W.QScrollArea):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(C.Qt.ScrollBarAlwaysOff)
        self.content = W.QWidget()
        self.box = layout(self.content, margins=(16, 16, 16, 18), gap=9)
        self.setWidget(self.content)

    @property
    def scene(self):
        return self.host.scene

    def add(self, widget):
        self.box.addWidget(widget)
        return widget

    def section(self, text, line=True):
        if line:
            self.box.addSpacing(4)
            self.add(divider())
        self.add(label(text, "section"))

    def row(self, name, editor, *, width=132, tip=""):
        title = label(name)
        title.setFixedWidth(width)
        if tip:
            editor.setToolTip(tip)
            title.setToolTip(tip)
        self.add(strip(title, (editor, 1)))
        return editor

    def bind(self, obj, key, *, draw=False, refresh=None, scale=1):
        def update(val):
            obj[key] = val / scale if scale != 1 else val
            if refresh:
                refresh()
            self.host.changed(draw)

        return update

    def number(
        self,
        obj,
        key,
        text,
        lo,
        hi,
        step=1,
        digits=2,
        *,
        suffix="",
        draw=False,
        integer=False,
        scale=1,
        refresh=None,
        tip="",
    ):
        changed = self.bind(obj, key, draw=draw, refresh=refresh, scale=scale)
        editor = Numeric(
            obj[key] * scale, (lo, hi), step, 0 if integer else digits, changed, suffix, integer=integer
        )
        return self.row(text, editor, tip=tip)

    def check(self, obj, key, text, draw=False, refresh=None):
        cb = W.QCheckBox(text)
        cb.setChecked(obj[key])
        cb.toggled.connect(self.bind(obj, key, draw=draw, refresh=refresh))
        return self.add(cb)

    def vec(self, vec, title, lo=-10000, hi=10000, step=1, digits=2, draw=True):
        self.add(label(title, "subtle"))
        controls = []
        for i, color in enumerate(["#e79a8c", "#70d6b8", "#81b7ed"]):
            prefix = label("XYZ"[i])
            prefix.setStyleSheet("font-weight:600; color:" + color)
            controls += [
                prefix,
                (
                    Numeric(
                        vec[i], (lo, hi), step, digits, self.bind(vec, i, draw=draw), integer=digits == 0
                    ),
                    1,
                ),
            ]
        self.add(strip(*controls, gap=5))


class SourceProfile(W.QDialog):
    def __init__(self, parent, source):
        super().__init__(parent)
        self.setWindowTitle("热源随时间变化")
        self.setMinimumSize(780, 470)
        box = layout(self, margins=18, gap=12)
        box.addWidget(label("功率、中心偏移与热源宽度", "section"))
        box.addWidget(
            label(
                "相邻时间点的热量分布线性插值，两端保持端点值。后两列分别缩放横向和竖向的 σ。",
                "hint",
                wrap=True,
            )
        )
        self.table = W.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["时间 / s", "功率倍率", "ΔX / mm", "ΔY / mm", "ΔZ / mm", "σ XY 倍率", "σ Z 倍率"]
        )
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        box.addWidget(self.table, 1)
        for row in profile_rows(source):
            self.append(row)
        box.addWidget(
            strip(
                button("增加时间点", self.add_row, "plus"),
                button("删除行", self.remove_row),
                button("改为恒功率", self.constant),
                None,
                button("取消", self.reject, style="quiet"),
                button("应用", self.accept, style="primary"),
            )
        )

    def append(self, values):
        i = self.table.rowCount()
        self.table.insertRow(i)
        for column, value in enumerate(values):
            self.table.setItem(i, column, W.QTableWidgetItem(f"{value:g}"))

    def read(self):
        return [
            [float(self.table.item(i, j).text()) for j in range(7)] for i in range(self.table.rowCount())
        ]

    def add_row(self):
        try:
            v = self.read()[-1] if self.table.rowCount() else [-1, 1, 0, 0, 0, 1, 1]
        except (AttributeError, ValueError):
            W.QMessageBox.warning(self, "热源", "请先填写有效数字")
            return
        self.append([v[0] + 1, *v[1:]])
        self.table.scrollToBottom()

    def remove_row(self):
        for row in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(row)

    def constant(self):
        self.table.setRowCount(0)
        self.append([0, 1, 0, 0, 0, 1, 1])

    def accept(self):
        try:
            self.values = self.read()
            table = np.asarray(self.values)
            if (
                not self.values
                or not np.isfinite(table).all()
                or (np.diff(table[:, 0]) <= 0).any()
                or (table[:, :2] < 0).any()
                or (table[:, 5:] <= 0).any()
            ):
                raise ValueError
        except (ValueError, AttributeError):
            W.QMessageBox.warning(self, "热源", "时间须非负且严格递增，功率倍率非负，宽度倍率大于零。")
            return
        super().accept()


class Objects(Panel):
    def __init__(self, host):
        super().__init__(host)
        self.section("场景对象", False)
        self.list = self.add(W.QListWidget())
        self.list.setIconSize(C.QSize(16, 16))
        self.list.setFixedHeight(119)
        self.list.currentRowChanged.connect(self.properties)
        self.add(
            strip(
                (button("导入模型", self.import_file, "box"), 1),
                (button("添加热源", self.add_heat, "heat", color=AMBER), 1),
            )
        )
        body = W.QWidget()
        self.fields = layout(body, gap=9)
        self.add(body)
        self.box.addStretch()

    def refresh(self, key="rotor"):
        self.list.blockSignals(True)
        self.list.clear()
        self.keys = []

        def add(item, text, glyph, color):
            self.keys.append(item)
            self.list.addItem(W.QListWidgetItem(icon(glyph, color), text))

        r = self.scene["rotor"]
        add("rotor", "转轴与叶片" + ("   ·   内置" if r["builtin"] else "   ·   自定义"), "logo", ACCENT)
        add(
            "stand", "底座、支架与蜡烛" + ("" if self.scene["stand"] else "   ·   已禁用"), "box", "#7bcab7"
        )
        roles = {"rotor": "转动", "fixed": "固定", "guide": "参考"}
        for m in self.scene["meshes"]:
            add(m["id"], m["name"] + "   ·   " + roles[m["role"]], "box", m["color"])
        for i, s in enumerate(self.scene["sources"]):
            add(i, s["name"] + "   ·   热源", "heat", AMBER)
        self.list.setFixedHeight(min(6, max(3, len(self.keys))) * 34 + 5)
        self.list.blockSignals(False)
        self.list.setCurrentRow(self.keys.index(key) if key in self.keys else 0)
        self.verticalScrollBar().setValue(0)

    def properties(self, row):
        if row < 0:
            return
        self.key = self.keys[row]
        self.host.cancel_placement()
        clear(self.fields)
        original = self.box
        self.box = self.fields
        try:
            key = self.key
            if key == "rotor":
                self.rotor_fields()
            elif key == "stand":
                self.section("底座与蜡烛")
                self.check(self.scene, "stand", "启用固定曲面", True, lambda: self.refresh("stand"))
                self.add(
                    label(
                        "底盘直径 90 mm。固定曲面也会阻挡气流。烛芯处的热源可单独移动、调节或移除。",
                        "hint",
                        wrap=True,
                    )
                )
            elif isinstance(key, int):
                self.source_fields(self.scene["sources"][key])
            else:
                self.mesh_fields(next(m for m in self.scene["meshes"] if m["id"] == key))
        finally:
            self.box = original
        self.host.selection_changed()

    def placement(self, vec):
        self.vec(vec, "中心位置  /  mm")
        self.place = self.add(
            button(
                "在视口定位",
                lambda on: self.host.arm_placement(vec if on else None),
                "target",
                color=ACCENT,
                check=True,
                tip="在 3D 视口中单击放置。俯视调 X/Y，正视调 X/Z，侧视调 Y/Z。",
            )
        )

    def rotor_fields(self):
        r = self.scene["rotor"]
        self.section("转动组件")
        self.check(r, "builtin", "使用内置转盘", True, lambda: self.refresh("rotor"))
        if r["builtin"]:
            self.number(r, "blades", "叶片数量", 2, 64, integer=True, draw=True)
            self.number(
                r,
                "pitch_deg",
                "倾角",
                -85,
                85,
                1,
                1,
                suffix=" °",
                draw=True,
                tip="正倾角在向上的气流中产生俯视顺时针力矩",
            )
            self.number(r, "radius_mm", "转盘半径", 5, 1000, suffix=" mm", draw=True)
            self.check(r, "pendants", "安装 5 个吊饰", True)
        else:
            self.add(label("将导入模型设为转动体，在下方指定共用的竖直转轴。", "hint", wrap=True))
        self.placement(r["pivot_mm"])
        self.section("轴承与惯量")
        self.check(r, "locked", "锁定转轴并记录气动力矩")
        self.number(
            r,
            "initial_rpm",
            "初始转速",
            -2000,
            2000,
            0.5,
            suffix=" rpm",
            tip="从上方看，逆时针为正，顺时针为负",
        )
        self.number(r, "initial_deg", "初始角度", -3600, 3600, 5, 1, suffix=" °", draw=True)
        self.number(r, "inertia_g_cm2", "总转动惯量", 0.01, 1e8, 1, 3, suffix=" g·cm²")
        self.number(r, "dry_uNm", "干摩擦", 0, 1e6, 0.001, 4, suffix=" µN·m")
        self.number(r, "viscous_uNms", "线性阻力", 0, 1e6, 0.001, 4, suffix=" µN·m·s")
        self.number(r, "drag_uNms2", "二次阻力", 0, 1e6, 0.001, 4, suffix=" µN·m·s²")
        self.number(r, "skin", "转盘切向耦合", 0, 1, 0.005, 3)
        self.number(
            r,
            "grip",
            "法向耦合系数",
            0.01,
            20,
            0.05,
            2,
            suffix=" m/s",
            tip="各曲面的法向应力为密度 × 系数 × 法向相对速度。提高系数会减小时间步。",
        )
        self.add(
            label("俯视顺时针为负。惯量包含所有转动部件，改变几何后可按实际质量调整。", "hint", wrap=True)
        )

    def source_fields(self, s):
        self.section("热源")
        name = W.QLineEdit(s["name"])
        name.editingFinished.connect(lambda: self.rename(s, name))
        self.row("名称", name)
        self.number(s, "power_w", "对流功率", 0, 10000, 1, 2, suffix=" W", draw=True)
        self.placement(s["position_mm"])
        self.vec(s["sigma_mm"], "高斯分布宽度 σ  /  mm", 0.01, 1000, 0.5)
        self.add(button(f"编辑时间曲线   ·   {len(s['profile'])} 个点", lambda: self.profile(s)))
        self.add(label("给空气的热功率随时间曲线变化。编辑视图的火焰图标标记源位置。", "hint", wrap=True))
        self.add(
            strip(
                (button("复制热源", lambda: self.add_heat(template=s)), 1),
                (button("删除热源", self.remove, style="destroy"), 1),
            )
        )

    def rename(self, obj, control):
        value = control.text().strip()
        if value and value != obj["name"]:
            obj["name"] = value
            self.list.currentItem().setText(value)
            self.host.changed(False)
        else:
            control.setText(obj["name"])

    def profile(self, source):
        dlg = SourceProfile(self, source)
        if dlg.exec():
            source["profile"] = dlg.values
            self.host.changed(True)
            self.properties(self.list.currentRow())

    def mesh_fields(self, m):
        self.section("三角曲面")
        title = W.QLineEdit(m["name"])
        title.editingFinished.connect(lambda: self.rename(m, title))
        self.row("名称", title)
        roles = [
            ("rotor", "转动体  ·  共用 Z 轴"),
            ("fixed", "固定体  ·  参与流动"),
            ("guide", "参考模型  ·  只显示"),
        ]
        self.row(
            "类型",
            Choice(
                roles, m["role"], self.bind(m, "role", draw=True, refresh=lambda: self.refresh(m["id"]))
            ),
            width=83,
        )
        self.add(
            button(
                "用此模型替换内置转盘",
                lambda: self.replace_rotor(m),
                "logo",
                tip="禁用内置转盘，将此模型的局部原点放到转轴中心，保留轴承参数。",
            )
        )
        self.mesh_size = self.add(label("", "subtle", wrap=True))
        self.refresh_mesh_size(m)
        self.number(m, "scale", "比例  mm / 单位", 0.000001, 1e6, 0.1, 6, draw=True)
        self.add(
            strip(
                *[
                    (button(unit, lambda _, x=x: self.unit(m, x)), 1)
                    for unit, x in [("mm", 1), ("cm", 10), ("m", 1000), ("in", 25.4)]
                ]
            )
        )
        self.check(m, "center", "将包围盒中心作为局部原点", True)
        self.placement(m["position_mm"])
        self.vec(m["rotation_deg"], "局部旋转  /  °    X → Y → Z", -3600, 3600, 5)
        self.number(m, "skin", "切向耦合", 0, 1, 0.005, 3)
        count = len(self.host.assets[m["id"]])
        self.add(
            label(
                f"{count:,} 个三角面。转动体绕「转轴与叶片」设定的轴旋转，表面模型允许开口。",
                "hint",
                wrap=True,
            )
        )
        self.add(
            strip(
                (button("更换颜色", lambda: self.color(m)), 1),
                (button("删除模型", self.remove, style="destroy"), 1),
            )
        )

    def unit(self, m, x):
        m["scale"] = x
        self.host.changed(True)
        self.properties(self.list.currentRow())

    def replace_rotor(self, m):
        rotor = self.scene["rotor"]
        rotor["builtin"] = False
        m.update(role="rotor", position_mm=list(rotor["pivot_mm"]), skin=rotor["skin"])
        self.host.changed(True)
        self.refresh(m["id"])
        self.host.status("已对齐转轴。可继续调整模型位置，并在「转轴与叶片」核对总转动惯量。")

    def refresh_mesh_size(self, m):
        span = np.ptp(self.host.assets[m["id"]], axis=(0, 1)) * m["scale"]
        self.mesh_size.setText("局部尺寸   " + " × ".join(f"{d:.2f}" for d in span) + " mm")

    def color(self, m):
        col = W.QColorDialog.getColor(G.QColor(m["color"]), self, "曲面颜色")
        if col.isValid():
            m["color"] = col.name()
            self.host.changed(True)
            self.refresh(m["id"])

    def add_heat(self, checked=False, *, template=None):
        sources = self.scene["sources"]
        if template is not None:
            source = copy.deepcopy(template)
            source["position_mm"][0] += 10
        else:
            source = dict(
                position_mm=[10 * len(sources), 0, 46],
                sigma_mm=[4, 4, 6],
                power_w=20.0,
                profile=[[0, 1, 0, 0, 0]],
            )
        source["name"] = f"热源 {len(sources) + 1}"
        sources.append(source)
        self.host.changed(True)
        self.refresh(len(sources) - 1)

    def import_file(self, checked=False, *, path=None):
        if path is None:
            path, _ = W.QFileDialog.getOpenFileName(
                self, "导入曲面模型", "", "曲面模型 (*.stl *.obj *.ply *.vtp)"
            )
        if not path:
            return
        try:
            tri = import_mesh(path)
        except Exception as exc:
            self.host.error("无法读取模型", exc)
            return
        key = uuid.uuid4().hex
        self.host.assets[key] = tri
        span = float(np.ptp(tri, axis=(0, 1)).max())
        units = 1000 if span < 0.5 else (1 if span < 150 else 70 / span)
        self.scene["meshes"].append(
            dict(
                id=key,
                name=Path(path).stem,
                role="fixed",
                position_mm=[
                    0,
                    0,
                    min(90, self.scene["grid"]["cells"][2] * self.scene["grid"]["spacing_mm"] * 0.5),
                ],
                rotation_deg=[0, 0, 0],
                scale=units,
                center=True,
                skin=0.25,
                color="#86abc8",
            )
        )
        self.host.changed(True)
        self.refresh(key)
        self.host.status(f"已导入 {len(tri):,} 个三角面，当前比例 {units:.5g} mm / 单位，可在左侧调整")

    def remove(self):
        key = self.key
        if isinstance(key, int):
            self.scene["sources"].pop(key)
        elif key not in ("rotor", "stand"):
            self.scene["meshes"] = [m for m in self.scene["meshes"] if m["id"] != key]
            self.host.assets.pop(key)
        self.host.changed(True)
        self.refresh()


class Environment(Panel):
    def refresh(self):
        clear(self.box)
        grid, air = self.scene["grid"], self.scene["air"]
        self.section("计算域", False)
        presets = [
            (0, "选择预设分辨率"),
            (64, "快速   ·   64 × 64 × 96"),
            (96, "标准   ·   96 × 96 × 144"),
            (128, "视频标定   ·   128 × 128 × 192"),
            (160, "高分辨率   ·   160 × 160 × 240"),
        ]
        self.add(Choice(presets, 0, self.preset))
        self.vec(grid["cells"], "网格数   /   8 的倍数", 16, 1024, 8, 0)
        self.number(grid, "spacing_mm", "等距网格步长", 0.1, 20, 0.05, 5, suffix=" mm", draw=True)
        self.extent = self.add(label("", "hint", wrap=True))
        self.refresh_size()
        self.section("空气")
        self.number(air, "ambient_c", "环境温度", -100, 300, 1, 1, suffix=" °C")
        self.number(air, "gravity", "重力加速度", 0, 100, 0.1, 3, suffix=" m/s²")
        self.number(air, "rho", "参考密度", 0.01, 100, 0.01, 4, suffix=" kg/m³")
        self.number(air, "cp", "定压比热", 10, 10000, 1, 1, suffix=" J/(kg·K)")
        self.number(air, "nu", "运动黏度", 0.01, 10000, 0.1, 3, suffix=" mm²/s", scale=1e6)
        self.number(air, "alpha", "热扩散率", 0.01, 10000, 0.1, 3, suffix=" mm²/s", scale=1e6)
        self.section("六面边界条件")
        self.add(
            label("开放面允许环境空气流入和热空气排出。壁面默认绝热，勾选后可指定温度。", "hint", wrap=True)
        )
        for side, f in zip(
            ["−X   左", "＋X   右", "−Y   前", "＋Y   后", "−Z   底", "＋Z   顶"],
            self.scene["boundaries"],
            strict=True,
        ):
            self.boundary(side, f)
        self.box.addStretch()

    def refresh_size(self):
        grid = self.scene["grid"]
        a, b, c = np.asarray(grid["cells"]) * grid["spacing_mm"]
        note = ""
        if self.scene.get("video_reference") and (
            tuple(grid["cells"]) != (128, 128, 192) or not np.isclose(grid["spacing_mm"], 1.25)
        ):
            note = "\n当前网格与视频标定网格不同，转速会受分辨率影响。"
        self.extent.setText(
            f"{a:.1f} × {b:.1f} × {c:.1f} mm    ·    {np.prod(grid['cells']):,} 格\n"
            f"Z 轴向上，原点位于计算域底面中心。{note}"
        )

    def preset(self, n):
        if n:
            self.scene["grid"].update(cells=[n, n, 3 * n // 2], spacing_mm=160 / n)
            self.refresh()
            self.host.changed(True)

    def boundary(self, side, face):
        choices = [
            ("open", "开放"),
            ("wall", "无滑移壁面"),
            ("slip", "自由滑移壁面"),
            ("inlet", "速度入口"),
        ]

        def update_kind(kind):
            face.clear()
            face["type"] = kind
            if kind == "inlet":
                face["speed"] = 0.1
            self.refresh()
            self.host.changed(False)

        self.row(side, Choice(choices, face["type"], update_kind), width=80)
        if face["type"] == "open":
            return
        if face["type"] == "inlet":
            self.number(face, "speed", "     法向速度", 0, 10, 0.01, 3, suffix=" m/s")
        fixed = W.QCheckBox("指定温度")
        fixed.setChecked(face.get("temperature_c") is not None)
        temp = face.get("temperature_c", self.scene["air"]["ambient_c"])
        ctrl = Numeric(temp, (-100, 1500), 1, 1, self.bind(face, "temperature_c"), " °C")
        ctrl.setEnabled(fixed.isChecked())

        def toggle(on):
            ctrl.setEnabled(on)
            if on:
                face["temperature_c"] = ctrl.value()
            else:
                face.pop("temperature_c", None)
            self.host.changed(False)

        fixed.toggled.connect(toggle)
        self.add(strip(fixed, (ctrl, 1), margins=(14, 0, 0, 3)))


class Settings(Panel):
    def refresh(self):
        clear(self.box)
        run = self.scene["run"]
        self.section("计算任务", False)
        name = W.QLineEdit(self.scene["name"])
        name.textEdited.connect(self.bind(self.scene, "name"))
        self.row("名称", name, width=65)
        self.number(run, "duration_s", "模拟时长", 0.001, 1e6, 1, 3, suffix=" s")
        self.number(run, "frame_s", "保存帧间隔", 0.001, 60, 0.01, 3, suffix=" s")
        self.number(run, "checkpoint_s", "存档间隔", 0.01, 3600, 1, 2, suffix=" s")
        self.number(
            run,
            "stride",
            "回放抽样步长",
            1,
            16,
            integer=True,
            tip="每隔 N 个网格点保存一次温度和速度。求解和恢复存档始终使用完整分辨率。",
        )
        self.estimate = self.add(label("", "hint", wrap=True))
        self.section("数值设置")
        self.number(run, "cfl", "CFL 系数", 0.03, 0.48, 0.01, 3)
        self.number(run, "dt_max_ms", "最大时间步", 0.001, 5, 0.01, 3, suffix=" ms")
        self.number(run, "cycles", "压力 V 循环", 1, 8, integer=True)
        self.add(label("按气流速度和扩散率自动限制步长。增加 V 循环可以减小散度残差。", "hint", wrap=True))
        self.section("本机计算")
        self.row(
            "设备",
            Choice(
                [("cuda", "CUDA · 单张显卡"), ("cpu", "CPU · 小型验证")],
                self.host.device,
                self.host.set_device,
            ),
            width=65,
        )
        self.path_label = self.add(label(str(self.host.output), "subtle", wrap=True))
        self.add(button("选择输出目录", self.host.choose_output, "folder"))
        self.add(
            label(
                "每次提交创建独立目录。暂停会保存当前状态，异常退出后从最近的完整存档恢复。",
                "hint",
                wrap=True,
            )
        )
        self.box.addStretch()
        self.refresh_estimate()

    def refresh_estimate(self):
        run = self.scene["run"]
        n = np.asarray(self.scene["grid"]["cells"])
        frame = (n + run["stride"] - 1) // run["stride"]
        ram = int(4 * (8 * np.prod(n + 4) + 3.5 * np.prod(n)) + 8 * np.prod(frame))
        self.estimate.setText(
            f"回放分辨率  {' × '.join(map(str, frame))}\n"
            f"预计磁盘  {estimated_bytes(self.scene) / 1024**3:.2f} GiB    ·    "
            f"主场数组  {ram / 1024**2:.0f} MiB"
        )
