"""Qt controls for the desktop workbench."""

import math
from pathlib import Path

from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

ACCENT = "#54d9c7"
AMBER = "#ffb361"
MUTED = "#94aabe"
TEXT = "#e3edf7"

STYLE = """
* {color:#e3edf7; font-size:13px; outline:none;}
QWidget, QMainWindow {background:#131f2b;}
QMainWindow, #window {background:#0a131e;}
#header {background:#101b27;border-bottom:1px solid #314051;}
#title {font-size:17px;font-weight:700;letter-spacing:1px;color:#f3f8fd;background:transparent;}
#wordmark {font-size:12px;letter-spacing:2px;font-weight:600;color:#91a8bd;}
#toolbar {background:#182633;border-bottom:1px solid #2b3b4b;}
#toolbar QPushButton {border:0;background:transparent;}
#toolbar QPushButton:hover {background:#263b4d;}
#toolbar QPushButton:checked {background:#234146;color:#72e9d8;}
#bar {background:#101b27;border-top:1px solid #304052;}
#bar QLabel, #header QLabel, #toolbar QLabel {background:transparent;}
#separator {background:#354557;}
#subtle {color:#9cb1c6;font-size:12px;}
#hint {color:#91aac2;font-size:12px;padding:3px 0;}
#warning {color:#ffbe7d;font-size:12px;padding:3px 0;}
#section {font-size:14px;font-weight:600;color:#f4f8fc;margin-top:3px;}
#instrument {background:#0b1723;border:1px solid #263d50;border-radius:7px;}
#readout {font-size:25px;font-weight:bold;font-family:'Segoe UI';color:#67dfca;background:transparent;}
#value {color:#60d9c9;font-weight:600;}
#primary {background:#51d4c1;color:#092723;border-color:#51d4c1;font-weight:650;padding:6px 15px;}
#primary:hover {background:#74e4d5;border-color:#74e4d5;}
#primary:pressed {background:#47bead;}
#primary:disabled {background:#294742;border-color:#294742;color:#80a8a4;}
#primary[running="true"] {background:#ffc280;border-color:#ffc280;color:#38210a;}
#quiet {background:transparent;border-color:transparent;color:#c1d2e1;}
#quiet:hover {background:#263748;border-color:#263748;color:#f5fbff;}
#destroy {color:#f2a79f;}
QPushButton {padding:5px 10px; background:#203043;border:1px solid #34495f;
             border-radius:5px; min-height:18px;}
QPushButton:hover {background:#2b4155;border-color:#526c83;}
QPushButton:checked {background:#20443f;color:#89f4df;border-color:#3b917f;}
QPushButton:pressed {background:#213542;}
QPushButton:disabled, QComboBox:disabled, QLabel:disabled, QAbstractSpinBox:disabled {color:#64788b;}
QPushButton:focus, QComboBox:focus, QLineEdit:focus, QAbstractSpinBox:focus {border-color:#51bbae;}
QAbstractSpinBox, QLineEdit, QComboBox {padding:5px 7px;color:#ecf3fa;
    background:#0c1825; border:1px solid #304257;border-radius:5px;min-height:18px;selection-background-color:#216e72;}
QAbstractSpinBox:hover, QLineEdit:hover, QComboBox:hover {border-color:#486379;}
QComboBox {padding-right:18px;}
QComboBox::drop-down {border:none;width:23px;}
QComboBox::down-arrow {image:url("@icons/down.svg");width:15px;height:15px;}
QComboBox QAbstractItemView {padding:5px;background:#182635;border:1px solid #36495d;selection-background-color:#285050;}
QComboBox QAbstractItemView::item {padding:5px;}
QTabWidget::pane {border:0;border-top:1px solid #304153;}
QTabBar::tab {background:#162431;padding:11px 6px 10px;color:#9eb3c6;border-bottom:2px solid transparent;font-weight:600;}
QTabBar::tab:selected {color:#6de6d1;border-bottom:2px solid #54d9c7;background:#192d39;}
QTabBar::tab:hover {background:#203443;}
QTabBar::tab:disabled {color:#60778b;}
QScrollArea, QScrollBar {border:none;background:#131f2b;}
QScrollBar:vertical {width:9px;margin:0;}
QScrollBar:horizontal {height:9px;}
QScrollBar::handle {background:#35495d;border:2px solid #131f2b;border-radius:4px;min-height:22px;}
QScrollBar::handle:hover {background:#536d86;}
QScrollBar::add-line, QScrollBar::sub-line {width:0;height:0;}
QScrollBar::add-page, QScrollBar::sub-page {background:none;}
QSplitter::handle {background:#283849;}
QListWidget, QTableWidget {background:#0e1925;border:1px solid #293e51;border-radius:6px;
                            gridline-color:#2e4053;selection-background-color:#214343;}
QListWidget::item {padding:6px 8px;border-bottom:1px solid #213140;}
QListWidget::item:selected, QTableWidget::item:selected {background:#1f4146;color:#80eed9;}
QListWidget::item:hover {background:#223a4c;}
QHeaderView::section {background:#1b2b3d;color:#adc0d3;padding:7px;border:0;border-right:1px solid #24384a;}
QTableCornerButton::section {background:#1b2b3d;border:0;}
QCheckBox {spacing:7px;padding:3px 0;}
QCheckBox::indicator {width:15px;height:15px;border-radius:4px;border:1px solid #506479;background:#0f1a28;}
QCheckBox::indicator:checked {image:url("@icons/check.svg");border:1px solid #4ec4b2;background:#4ec4b2;}
QCheckBox::indicator:hover {border:1px solid #6cd8c4;}
QSlider {background:transparent;min-height:18px;}
QSlider::groove:horizontal {height:4px;background:#344658;border-radius:2px;}
QSlider::sub-page:horizontal {background:#4abfaf;border-radius:2px;}
QSlider::handle:horizontal {width:12px;height:12px;background:#75ecdb;border-radius:6px;margin:-4px 0;}
QSlider::handle:horizontal:hover {background:#edffff;}
QProgressBar {border:0;background:#25374a;height:5px;border-radius:2px;}
QProgressBar::chunk {background:#53d4c3;border-radius:2px;}
QMenu {padding:4px;background:#182737;border:1px solid #304456;}
QMenu::item {padding:7px 22px;}
QMenu::item:selected {background:#26505a;}
QToolTip {padding:5px;border:1px solid #405567;background:#111e2b;color:#e8f1fd;}
QDialogButtonBox QPushButton {min-width:60px;}
QPlainTextEdit {background:#0e1a26;border:1px solid #334358;border-radius:5px;}
""".replace("@icons", (Path(__file__).resolve().parent / "icons").as_posix())


def icon(kind, color=TEXT, size=20):
    """A few stroke icons with no dependency on the platform symbol font."""
    pm = G.QPixmap(2 * size, 2 * size)
    pm.fill(C.Qt.transparent)
    p = G.QPainter(pm)
    p.setRenderHint(G.QPainter.Antialiasing)
    p.scale(size / 12, size / 12)
    p.setPen(G.QPen(G.QColor(color), 1.7, C.Qt.SolidLine, C.Qt.RoundCap, C.Qt.RoundJoin))

    def line(*points):
        p.drawPolyline(G.QPolygonF([C.QPointF(*v) for v in points]))

    def ring(x, y, r):
        p.drawEllipse(C.QPointF(x, y), r, r)

    def box(x, y, w, h):
        p.drawRoundedRect(C.QRectF(x, y, w, h), 1.4, 1.4)

    if kind == "logo":
        p.translate(12, 12)
        p.setPen(C.Qt.NoPen)
        for i in range(10):
            p.setBrush(G.QColor(ACCENT if i != 0 else AMBER))
            p.drawRoundedRect(C.QRectF(-1.3, -10.8, 3.1, 6.9), 1, 1)
            p.rotate(36)
        ring(0, 0, 2.3)
    elif kind == "new":
        line((13, 2), (5, 2), (5, 22), (19, 22), (19, 8), (13, 2), (13, 8), (19, 8))
        line((9, 14), (15, 14))
        line((12, 11), (12, 17))
    elif kind == "folder":
        line((2, 5), (9, 5), (11, 8), (21, 8), (21, 11), (6, 11), (3, 19), (2, 5))
        line((3, 19), (19, 19), (22, 11), (21, 11))
    elif kind == "save":
        line((3, 3), (16, 3), (21, 8), (21, 21), (3, 21), (3, 3))
        line((7, 3), (7, 9), (15, 9), (15, 3))
        line((7, 21), (7, 14), (17, 14), (17, 21))
    elif kind == "heat":
        path = G.QPainterPath(C.QPointF(12, 22))
        path.cubicTo(-1, 19, 9, 8, 10, 3)
        path.cubicTo(11, 6, 14, 6, 14, 12)
        path.cubicTo(16, 11, 17, 8, 17, 8)
        path.cubicTo(19, 11, 24, 20, 12, 22)
        p.drawPath(path)
    elif kind == "box":
        line((12, 2), (21, 7), (21, 17), (12, 22), (3, 17), (3, 7), (12, 2))
        line((3, 7), (12, 12), (21, 7))
        line((12, 12), (12, 22))
    elif kind == "history":
        p.drawArc(C.QRectF(3.5, 3.5, 17, 17), 45 * 16, -245 * 16)
        p.drawArc(C.QRectF(3.5, 3.5, 17, 17), 45 * 16, 108 * 16)
        line((2, 5), (3.5, 10), (8, 8))
        line((12, 7), (12, 12), (15, 14))
    elif kind == "camera":
        line((2, 7), (7, 7), (9, 4), (15, 4), (17, 7), (22, 7), (22, 20), (2, 20), (2, 7))
        ring(12, 13, 4)
    elif kind == "target":
        ring(12, 12, 7)
        ring(12, 12, 1.8)
        for _ in range(4):
            line((12, 2), (12, 6))
            p.translate(12, 12)
            p.rotate(90)
            p.translate(-12, -12)
    elif kind in ("play", "next", "prev"):
        if kind == "prev":
            p.translate(24, 0)
            p.scale(-1, 1)
        if kind != "play":
            line((19, 5), (19, 19))
        p.setBrush(G.QColor(color))
        p.drawPolygon(G.QPolygonF([C.QPointF(6, 4), C.QPointF(17, 12), C.QPointF(6, 20)]))
    elif kind == "pause":
        p.setBrush(G.QColor(color))
        box(6, 5, 3, 14)
        box(15, 5, 3, 14)
    elif kind == "plus":
        line((4, 12), (20, 12))
        line((12, 4), (12, 20))
    elif kind == "dot":
        p.setBrush(G.QColor(color))
        ring(12, 12, 5)
    p.end()
    pm.setDevicePixelRatio(2)
    return G.QIcon(pm)


def label(text, name=None, *, wrap=False):
    obj = W.QLabel(text)
    obj.setTextFormat(C.Qt.PlainText)
    if name:
        obj.setObjectName(name)
    obj.setWordWrap(wrap)
    obj.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
    return obj


def button(text, action=None, glyph=None, style=None, color=TEXT, tip=None, *, check=False):
    obj = W.QPushButton(text)
    if style:
        obj.setObjectName(style)
    if glyph:
        obj.setIcon(icon(glyph, color))
        obj.setIconSize(C.QSize(17, 17))
    obj.setCheckable(check)
    obj.setCursor(C.Qt.PointingHandCursor)
    if tip:
        obj.setToolTip(tip)
    if action:
        obj.clicked.connect(action)
    return obj


def divider(vertical=False):
    d = W.QFrame()
    d.setObjectName("separator")
    if vertical:
        d.setFixedSize(1, 22)
    else:
        d.setFixedHeight(1)
    return d


def layout(parent=None, *, horizontal=False, margins=0, gap=8):
    obj = (W.QHBoxLayout if horizontal else W.QVBoxLayout)(parent)
    if isinstance(margins, int):
        margins = (margins,) * 4
    obj.setContentsMargins(*margins)
    obj.setSpacing(gap)
    return obj


def strip(*items, name=None, margins=0, gap=6):
    widget = W.QWidget()
    if name:
        widget.setObjectName(name)
    line = layout(widget, horizontal=True, margins=margins, gap=gap)
    for obj in items:
        if obj is None:
            line.addStretch()
        elif isinstance(obj, tuple):
            line.addWidget(*obj)
        else:
            line.addWidget(obj)
    return widget


def clear(box):
    while box.count():
        item = box.takeAt(0)
        if item.widget():
            item.widget().hide()
            item.widget().deleteLater()
        elif item.layout():
            clear(item.layout())


class Numeric(W.QDoubleSpinBox):
    def __init__(self, value, limits, step, decimals, changed, suffix="", integer=False):
        super().__init__()
        self.setDecimals(decimals)
        self.setRange(*limits)
        self.setSingleStep(step)
        self.setValue(value)
        self.setSuffix(suffix)
        self.setAlignment(C.Qt.AlignRight)
        self.setButtonSymbols(W.QAbstractSpinBox.NoButtons)
        self.setMinimumWidth(44)
        self.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
        self.setKeyboardTracking(False)
        self.setLocale(C.QLocale.c())
        if changed:
            self.valueChanged.connect(lambda x: changed(int(round(x)) if integer else x))

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class Choice(W.QComboBox):
    def __init__(self, entries, key=None, changed=None):
        super().__init__()
        for k, text in entries:
            self.addItem(text, k)
        self.setCurrentIndex(max(0, self.findData(key)))
        self.setSizePolicy(W.QSizePolicy.Preferred, W.QSizePolicy.Fixed)
        if changed:
            self.currentIndexChanged.connect(lambda _: changed(self.currentData()))

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


def slider(value=50, high=100):
    control = W.QSlider(C.Qt.Horizontal)
    control.setRange(0, high)
    control.setValue(value)
    return control


class Ramp(W.QWidget):
    def __init__(self):
        super().__init__()
        self.colors = []
        self.setFixedHeight(10)

    def paintEvent(self, event):
        p = G.QPainter(self)
        brush = G.QLinearGradient(0, 0, self.width(), 0)
        for i, color in enumerate(self.colors):
            brush.setColorAt(i / (len(self.colors) - 1), G.QColor(color))
        p.setRenderHint(G.QPainter.Antialiasing)
        p.setBrush(brush)
        p.setPen(C.Qt.NoPen)
        p.drawRoundedRect(self.rect(), 4, 4)
        p.end()


class Curve(W.QWidget):
    """Interactive rotation history. Values are clockwise positive here."""

    seek = C.Signal(float)

    def __init__(self):
        super().__init__()
        self.model, self.measured = [], []
        self.duration = 1
        self.time = 0
        self.setMinimumHeight(148)
        self.setMaximumHeight(196)
        self.setCursor(C.Qt.CrossCursor)
        self.setMouseTracking(True)

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        p.setFont(G.QFont("Segoe UI", 9))
        w, h = self.width() - 48, self.height() - 38
        x0, y0 = 35, self.height() - 24
        points = [v for _, v in self.model + self.measured] + [0.0, 1.0]
        high = math.ceil(max(points) * 1.06)
        low = math.floor(min(points) * 1.06)
        dx, dy = w / self.duration, h / (high - low)
        fx, fy = lambda t: x0 + t * dx, lambda y: y0 - (y - low) * dy
        for i in range(4):
            value = low + i * (high - low) / 3
            p.setPen(G.QColor("#334658"))
            p.drawLine(C.QPointF(x0, fy(value)), C.QPointF(x0 + w, fy(value)))
            p.setPen(G.QColor(MUTED))
            p.drawText(
                C.QRectF(0, fy(value) - 9, x0 - 6, 18), C.Qt.AlignRight | C.Qt.AlignVCenter, f"{value:.1f}"
            )
        for i in range(5):
            t = self.duration * i / 4
            p.drawText(
                C.QRectF(fx(t) - 20, y0 + 3, 40, 18),
                C.Qt.AlignCenter,
                f"{t:g}" if t % 1 == 0 else f"{t:.1f}",
            )
        p.setClipRect(C.QRectF(x0 - 2, 10, w + 5, h + 8))
        if self.model:
            curve = G.QPolygonF([C.QPointF(fx(t), fy(v)) for t, v in self.model])
            p.setPen(G.QPen(G.QColor(ACCENT), 2.2))
            p.drawPolyline(curve)
        p.setPen(C.Qt.NoPen)
        p.setBrush(G.QColor(AMBER))
        for t, v in self.measured:
            if 0 <= t <= self.duration:
                p.drawEllipse(C.QPointF(fx(t), fy(v)), 2.35, 2.35)
        p.setPen(G.QPen(G.QColor("#d6eff7"), 1, C.Qt.DashLine))
        p.drawLine(C.QPointF(fx(self.time), 12), C.QPointF(fx(self.time), y0))
        p.end()

    def mousePressEvent(self, event):
        self._locate(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & C.Qt.LeftButton:
            self._locate(event)

    def _locate(self, event):
        self.seek.emit(max(0, min(1, (event.position().x() - 35) / (self.width() - 48))) * self.duration)
