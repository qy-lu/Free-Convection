"""
Interactive viewer for a ParaView .pvd time series (e.g. written by WriteVTK.jl's paraview_collection).

Install:
    pip install pyvista pyvistaqt PySide6-Essentials

Usage:
    python scripts/view_pvd.py                    # opens a file dialog
    python scripts/view_pvd.py path/to/out.pvd    # opens this file
    python scripts/view_pvd.py cpu_1r_bottom_40x40x40_3   # find convection.pvd under out/<name>/
    python scripts/view_pvd.py out.pvd --field T  # choose the scalar field (default: T)
    python scripts/view_pvd.py out.pvd --mode band --step -1 --screenshot band.png   # one image, no window
    python scripts/view_pvd.py out.pvd --mesh part.stl    # same coordinates and units as the PVD
    python scripts/view_pvd.py JOB_DIRECTORY              # CandleFlow mesh and flow playback

Window:
    left panel  : view mode (Slices / Band), time step slider, play / pause, slice positions,
                  band value and tolerance, Save PNG (file dialog), Reset view
    right       : 3D view (rotate with the left mouse button, zoom with the wheel)
    keys        : space = play / pause, left / right arrow = previous / next time step
Modes:
    Slices : three orthogonal slices, each one can be moved or hidden independently
    Band   : every region where |field - value| <= tolerance, shown by its two bounding isosurfaces
"""

import argparse
import glob
import os
from pathlib import Path
import sys

import numpy as np
import pyvista as pv

# ---------- look ----------
BG_BOTTOM = "#ffffff"
BG_TOP = "#eef2f7"
TEXT = "#1f2933"
MUTED = "#7b8794"
ACCENT = "#2f80ed"
OUTLINE = "#9aa5b1"
CMAP = "coolwarm"
SCALAR_BAR = dict(vertical=True, position_x=0.88, position_y=0.25, width=0.04, height=0.5,
                  title_font_size=16, label_font_size=13, n_labels=5, fmt="%.2f", color=TEXT)
AXES = ("x", "y", "z")


def first_block(data):
    """PVDReader returns a MultiBlock; take the first non-empty dataset."""
    while isinstance(data, pv.MultiBlock):
        blocks = [b for b in data if b is not None]
        if not blocks:
            raise RuntimeError("The .pvd file contains no datasets at this time step.")
        data = blocks[0]
    return data


class Scene:
    """Data and 3D actors. Works with any PyVista plotter (Qt window or off-screen)."""

    MODES = ("slice", "band")

    def __init__(self, path, field="T", mode="slice", meshes=()):
        self.path = path
        self.field = field
        self.mode = mode
        self.index = 0
        self.plotter = None
        self.reader = pv.PVDReader(path)
        self.times = list(self.reader.time_values) or [0.0]
        self.meshes = meshes
        self.frame = self.read_frame(0)

        self.grid = pv.ImageData(dimensions=self.dims, origin=self.origin, spacing=self.spacing)
        self.grid.point_data[field] = self.frame.ravel(order="F")
        lo, hi = float(self.frame.min()), float(self.frame.max())
        self.clim = (lo, hi)
        span = hi - lo if hi > lo else 1.0
        self.band_value = 0.5 * (lo + hi)
        self.band_tol = 0.05 * span
        self.tol_range = (1e-3 * span, 0.25 * span)

        # slices: one ImageData plane per axis, moved and refilled in place
        self.slice_index = [d // 2 for d in self.dims]
        self.slice_visible = [True, True, True]
        self.planes = []
        for a in range(3):
            pdims = list(self.dims)
            pdims[a] = 1
            plane = pv.ImageData(dimensions=pdims, spacing=self.spacing, origin=self.origin)
            plane.point_data[field] = np.zeros(plane.n_points)
            self.planes.append(plane)
        self.band = pv.PolyData()
        self.actors = {}
        self.static_done = False

    # ---------- geometry ----------
    def read_frame(self, i):
        # Keep a single field in memory even for multi-gigabyte collections.
        self.reader.set_active_time_value(self.times[i])
        mesh = first_block(self.reader.read())
        if not isinstance(mesh, pv.ImageData):
            raise ValueError("Only ImageData (.vti) time series are supported.")
        if self.field not in mesh.point_data:
            raise ValueError(f"Field '{self.field}' not found in {', '.join(mesh.array_names)}")
        if not hasattr(self, "dims"):
            self.dims = tuple(mesh.dimensions)
            self.origin = np.asarray(mesh.origin, dtype=float)
            self.spacing = np.asarray(mesh.spacing, dtype=float)
        if (tuple(mesh.dimensions) != self.dims or not np.allclose(mesh.origin,self.origin)
                or not np.allclose(mesh.spacing,self.spacing)):
            raise ValueError("Changing grid geometry is not supported for PVD playback.")
        return np.asarray(mesh.point_data[self.field]).reshape(self.dims, order="F").copy()

    def coord(self, axis, i):
        return self.origin[axis] + i * self.spacing[axis]

    def update_plane(self, a):
        T = self.frame
        i = self.slice_index[a]
        plane = self.planes[a]
        o = self.origin.copy()
        o[a] = self.coord(a, i)
        plane.origin = o
        data = np.take(T, [i], axis=a)          # keeps the 3D shape with length 1 along axis a
        plane.point_data[self.field][:] = data.ravel(order="F")
        plane.Modified()

    def update_band(self):
        self.grid.point_data[self.field][:] = self.frame.ravel(order="F")
        self.grid.Modified()
        levels = [self.band_value - self.band_tol, self.band_value + self.band_tol]
        iso = self.grid.contour(isosurfaces=levels, scalars=self.field, method="flying_edges",
                                compute_normals=True)
        self.band.copy_from(iso if iso.n_points > 0 else pv.PolyData())

    def update_data(self):
        if self.mode == "slice":
            for a in range(3):
                self.update_plane(a)
        else:
            self.update_band()

    # ---------- actors ----------
    def build(self, plotter):
        """(Re)create the actors of the current mode."""
        self.plotter = plotter
        for name in list(self.actors):
            plotter.remove_actor(self.actors.pop(name), render=False)
        if not self.static_done:
            plotter.set_background(BG_BOTTOM, top=BG_TOP)
            plotter.enable_anti_aliasing("fxaa")
            plotter.add_mesh(self.grid.outline(), color=OUTLINE, line_width=1.2, name="outline")
            for index, path in enumerate(self.meshes):
                plotter.add_mesh(pv.read(path), name=f"mesh-{index}", color="#376295",
                                 opacity=0.85, smooth_shading=True)
            plotter.add_axes(color=TEXT)
            self.static_done = True
        kw = dict(scalars=self.field, clim=self.clim, cmap=CMAP,
                  scalar_bar_args=dict(title=self.field, **SCALAR_BAR))
        self.update_data()
        if self.mode == "slice":
            for a in range(3):
                act = plotter.add_mesh(self.planes[a], name=f"slice_{AXES[a]}", lighting=False, **kw)
                act.SetVisibility(self.slice_visible[a])
                self.actors[f"slice_{AXES[a]}"] = act
        else:
            self.actors["band"] = plotter.add_mesh(self.band, name="band", opacity=0.8, ambient=0.25,
                                                   diffuse=0.8, specular=0.25, specular_power=20, **kw)
        plotter.render()

    def set_mode(self, mode):
        self.mode = mode
        self.build(self.plotter)

    def set_index(self, i):
        index = int(i) % len(self.times)
        if index != self.index:
            self.frame = self.read_frame(index)
            self.index = index
        self.update_data()
        self.plotter.render()

    def set_slice(self, a, i=None, visible=None):
        if i is not None:
            self.slice_index[a] = int(i)
            self.update_plane(a)
        if visible is not None:
            self.slice_visible[a] = bool(visible)
            if f"slice_{AXES[a]}" in self.actors:
                self.actors[f"slice_{AXES[a]}"].SetVisibility(self.slice_visible[a])
        self.plotter.render()

    def set_band(self, value=None, tol=None):
        if value is not None:
            self.band_value = float(value)
        if tol is not None:
            self.band_tol = float(tol)
        if self.mode == "band":
            self.update_band()
            self.plotter.render()


# ---------------------------------------------------------------------------------------------------------
# Qt window
# ---------------------------------------------------------------------------------------------------------
STYLE = f"""
QWidget {{ font-family: 'Segoe UI', 'Helvetica Neue', Arial; font-size: 10pt; color: {TEXT}; }}
QWidget#panel {{ background: #f7f9fc; border-right: 1px solid #e1e6ee; }}
QLabel[class="title"] {{ font-size: 13pt; font-weight: 600; }}
QLabel[class="section"] {{ color: {MUTED}; font-size: 8.5pt; font-weight: 600; margin-top: 10px; }}
QLabel[class="muted"] {{ color: {MUTED}; }}
QPushButton {{ background: white; border: 1px solid #d5dbe3; border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover {{ background: #eef4fd; border-color: {ACCENT}; }}
QPushButton:pressed {{ background: #dce9fb; }}
QPushButton:checked {{ background: {ACCENT}; color: white; border-color: {ACCENT}; }}
QPushButton#primary {{ background: {ACCENT}; color: white; border-color: {ACCENT}; font-weight: 600; }}
QPushButton#primary:hover {{ background: #1f6fd8; }}
QSlider::groove:horizontal {{ height: 4px; background: #d5dbe3; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: white; border: 2px solid {ACCENT}; width: 14px; height: 14px;
                              margin: -7px 0; border-radius: 9px; }}
QSlider::handle:horizontal:hover {{ background: #eef4fd; }}
QDoubleSpinBox, QSpinBox {{ background: white; border: 1px solid #d5dbe3; border-radius: 5px; padding: 2px 4px; }}
"""


def run_gui(path, field, mode, step, meshes=()):
    os.environ.setdefault("QT_API", "pyside6")
    from pyvistaqt import QtInteractor
    from qtpy import QtCore, QtGui, QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setStyleSheet(STYLE)

    if path is None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(None, "Open a .pvd file", os.getcwd(),
                                                        "ParaView collection (*.pvd);;All files (*)")
        if not path:
            sys.exit("No file selected.")

    scene = Scene(path, field, mode, meshes)
    nsteps = len(scene.times)
    FINE = 1000   # float sliders are integer QSliders with this many steps

    win = QtWidgets.QMainWindow()
    win.setWindowTitle(f"PVD viewer - {os.path.basename(path)}")
    win.resize(1500, 920)
    central = QtWidgets.QWidget()
    win.setCentralWidget(central)
    root = QtWidgets.QHBoxLayout(central)
    root.setContentsMargins(0, 0, 0, 0)
    root.setSpacing(0)

    panel = QtWidgets.QWidget()
    panel.setObjectName("panel")
    panel.setFixedWidth(310)
    lay = QtWidgets.QVBoxLayout(panel)
    lay.setContentsMargins(16, 16, 16, 16)
    lay.setSpacing(6)
    root.addWidget(panel)

    plotter = QtInteractor(central)
    root.addWidget(plotter.interactor, 1)
    scene.build(plotter)
    plotter.view_isometric()

    def label(text, cls=None):
        w = QtWidgets.QLabel(text)
        if cls:
            w.setProperty("class", cls)
        return w

    def hslider(n, value):
        s = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        s.setRange(0, n)
        s.setValue(value)
        return s

    lay.addWidget(label(os.path.basename(path), "title"))
    lay.addWidget(label(f"{scene.dims[0]}×{scene.dims[1]}×{scene.dims[2]} points · {nsteps} steps", "muted"))

    # --- mode ---
    lay.addWidget(label("VIEW", "section"))
    row = QtWidgets.QHBoxLayout()
    mode_group = QtWidgets.QButtonGroup(win)
    mode_buttons = {}
    for m, text in (("slice", "Slices"), ("band", "Band")):
        b = QtWidgets.QPushButton(text)
        b.setCheckable(True)
        b.setChecked(m == scene.mode)
        mode_group.addButton(b)
        row.addWidget(b)
        mode_buttons[m] = b
    lay.addLayout(row)

    # --- time ---
    lay.addWidget(label("TIME", "section"))
    time_slider = hslider(nsteps - 1, 0)
    time_label = label("", "muted")
    lay.addWidget(time_slider)
    lay.addWidget(time_label)
    row = QtWidgets.QHBoxLayout()
    play = QtWidgets.QPushButton("▶  Play")
    play.setObjectName("primary")
    fps = QtWidgets.QSpinBox()
    fps.setRange(1, 60)
    fps.setValue(10)
    fps.setSuffix(" fps")
    row.addWidget(play, 1)
    row.addWidget(fps)
    lay.addLayout(row)

    # --- slices ---
    slice_box = QtWidgets.QWidget()
    sl = QtWidgets.QVBoxLayout(slice_box)
    sl.setContentsMargins(0, 0, 0, 0)
    sl.addWidget(label("SLICES", "section"))
    slice_widgets = []
    for a in range(3):
        head = QtWidgets.QHBoxLayout()
        cb = QtWidgets.QCheckBox(f"{AXES[a]} slice")
        cb.setChecked(True)
        pos = label("", "muted")
        head.addWidget(cb)
        head.addStretch(1)
        head.addWidget(pos)
        s = hslider(scene.dims[a] - 1, scene.slice_index[a])
        sl.addLayout(head)
        sl.addWidget(s)
        slice_widgets.append((cb, s, pos))
    lay.addWidget(slice_box)

    # --- band ---
    band_box = QtWidgets.QWidget()
    bl = QtWidgets.QVBoxLayout(band_box)
    bl.setContentsMargins(0, 0, 0, 0)
    bl.addWidget(label("BAND", "section"))
    lo, hi = scene.clim
    tlo, thi = scene.tol_range

    def float_control(title, vmin, vmax, value, decimals=3):
        head = QtWidgets.QHBoxLayout()
        spin = QtWidgets.QDoubleSpinBox()
        spin.setDecimals(decimals)
        spin.setRange(vmin, vmax)
        spin.setSingleStep((vmax - vmin) / 100)
        spin.setValue(value)
        head.addWidget(label(title))
        head.addStretch(1)
        head.addWidget(spin)
        s = hslider(FINE, round((value - vmin) / (vmax - vmin) * FINE))
        bl.addLayout(head)
        bl.addWidget(s)
        return s, spin

    val_slider, val_spin = float_control(f"{field} value", lo, hi, scene.band_value)
    tol_slider, tol_spin = float_control("tolerance ±", tlo, thi, scene.band_tol)
    lay.addWidget(band_box)

    # --- actions ---
    lay.addStretch(1)
    lay.addWidget(label("EXPORT", "section"))
    scale = QtWidgets.QSpinBox()
    scale.setRange(1, 4)
    scale.setValue(2)
    scale.setPrefix("×")
    scale.setToolTip("resolution of the PNG relative to the 3D view")
    save = QtWidgets.QPushButton("Save PNG…")
    reset = QtWidgets.QPushButton("Reset view")
    row = QtWidgets.QHBoxLayout()
    row.addWidget(save, 1)
    row.addWidget(scale)
    lay.addLayout(row)
    lay.addWidget(reset)
    status = label("", "muted")
    status.setWordWrap(True)
    lay.addWidget(status)

    # --- behaviour ---
    def refresh_labels():
        time_label.setText(f"step {scene.index + 1} / {nsteps}    t = {scene.times[scene.index]:.4g}")
        for a, (cb, s, pos) in enumerate(slice_widgets):
            pos.setText(f"{AXES[a]} = {scene.coord(a, scene.slice_index[a]):.3f}")
        slice_box.setVisible(scene.mode == "slice")
        band_box.setVisible(scene.mode == "band")

    def on_mode(button):
        m = next(k for k, b in mode_buttons.items() if b is button)
        if m != scene.mode:
            scene.set_mode(m)
            refresh_labels()

    def on_time(v):
        scene.set_index(v)
        refresh_labels()

    timer = QtCore.QTimer(win)

    def toggle_play():
        if timer.isActive():
            timer.stop()
            play.setText("▶  Play")
        else:
            timer.start(int(1000 / fps.value()))
            play.setText("❚❚  Pause")

    timer.timeout.connect(lambda: time_slider.setValue((time_slider.value() + 1) % nsteps))
    fps.valueChanged.connect(lambda v: timer.setInterval(int(1000 / v)))

    def link(slider, spin, vmin, vmax, setter):
        """Keep a float slider and its spin box in sync and call setter on every change."""
        busy = [False]

        def from_slider(i):
            if busy[0]:
                return
            busy[0] = True
            x = vmin + (vmax - vmin) * i / FINE
            spin.setValue(x)
            setter(x)
            busy[0] = False

        def from_spin(x):
            if busy[0]:
                return
            busy[0] = True
            slider.setValue(round((x - vmin) / (vmax - vmin) * FINE))
            setter(x)
            busy[0] = False

        slider.valueChanged.connect(from_slider)
        spin.valueChanged.connect(from_spin)

    def save_png():
        folder = os.path.join(os.path.dirname(os.path.abspath(path)), "screenshots")
        name = f"{os.path.splitext(os.path.basename(path))[0]}_{scene.mode}_step{scene.index + 1:04d}.png"
        os.makedirs(folder, exist_ok=True)
        fname, _ = QtWidgets.QFileDialog.getSaveFileName(win, "Save PNG", os.path.join(folder, name),
                                                         "PNG image (*.png)")
        if fname:
            if not fname.lower().endswith(".png"):
                fname += ".png"
            plotter.screenshot(fname, scale=scale.value())
            status.setText(f"saved {fname}")

    def reset_view():
        plotter.view_isometric()
        plotter.reset_camera()

    mode_group.buttonClicked.connect(on_mode)
    time_slider.valueChanged.connect(on_time)       # live while dragging
    play.clicked.connect(toggle_play)
    for a, (cb, s, pos) in enumerate(slice_widgets):
        cb.toggled.connect(lambda on, a=a: scene.set_slice(a, visible=on))
        s.valueChanged.connect(lambda i, a=a: (scene.set_slice(a, i=i), refresh_labels()))
    link(val_slider, val_spin, lo, hi, lambda x: scene.set_band(value=x))
    link(tol_slider, tol_spin, tlo, thi, lambda x: scene.set_band(tol=x))
    save.clicked.connect(save_png)
    reset.clicked.connect(reset_view)
    QtGui.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Space), win, toggle_play)
    QtGui.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Right), win,
                    lambda: time_slider.setValue(min(time_slider.value() + 1, nsteps - 1)))
    QtGui.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Left), win,
                    lambda: time_slider.setValue(max(time_slider.value() - 1, 0)))

    # the default spin box arrows clash with the flat style; values are typed or changed with the wheel
    for spin in win.findChildren(QtWidgets.QAbstractSpinBox):
        spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
        spin.setMinimumWidth(70)

    if step:
        time_slider.setValue(step % nsteps)
    refresh_labels()
    win.show()
    return app, win, scene, plotter


def run_screenshot(path, field, mode, step, filename, scale=2, meshes=()):
    scene = Scene(path, field, mode, meshes)
    plotter = pv.Plotter(off_screen=True, window_size=(1400, 900))
    scene.build(plotter)
    plotter.view_isometric()
    scene.set_index(step)
    plotter.screenshot(filename, scale=scale)
    plotter.close()
    print(f"saved {filename}")


def resolve_path(arg):
    """Accept a .pvd path, a folder, or a short run name such as 'cpu_1r_bottom_40x40x40_3'.

    Tried in this order: the path itself (a file, or a folder containing a .pvd), <arg>.pvd,
    out/<arg>/<arg>.pvd, and any .pvd in out/<arg>/. Relative paths are tried from the current
    directory and from the repository root (the parent of scripts/).
    """
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    name = os.path.basename(os.path.normpath(arg))
    for base in (os.getcwd(), repo):
        for cand in (arg, arg + ".pvd", os.path.join("out", arg, name + ".pvd"), os.path.join("out", arg)):
            full = cand if os.path.isabs(cand) else os.path.join(base, cand)
            if os.path.isfile(full):
                return full
            if os.path.isdir(full):
                pvds = sorted(glob.glob(os.path.join(full, "*.pvd")))
                if pvds:
                    return pvds[0]
    sys.exit(f"Could not find a .pvd file for '{arg}' (tried the path itself, {arg}.pvd and out/{arg}/).")


def main():
    parser = argparse.ArgumentParser(description="Interactive viewer for CandleFlow jobs and PVD time series")
    parser.add_argument("path", nargs="?",
                        help=".pvd file, a folder, or a run name such as free_convection_3d_xpu_mpi "
                             "(looked up in out/<name>/); a file dialog opens if omitted")
    parser.add_argument("--field", default="T", help="scalar field to show (default: T)")
    parser.add_argument("--mesh", action="append", default=[], help="overlay a static mesh in PVD coordinates")
    parser.add_argument("--mode", choices=[*Scene.MODES,"volume","iso","arrows","mesh"])
    parser.add_argument("--step", type=int, help="frame index (negative counts from the end)")
    parser.add_argument("--screenshot", metavar="FILE",
                        help="render the start view to an image file and exit (no window)")
    args = parser.parse_args()

    if args.path and (Path(args.path)/"job.json").is_file():
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from candle.results import Result
        from candle.viewer import FIELDS, screenshot
        mode = args.mode or "volume"
        field = "rise" if args.field == "T" else args.field
        if mode=="band" or field not in FIELDS or args.mesh:
            parser.error("For CandleFlow use its embedded meshes, --mode iso and a field in " + ", ".join(FIELDS))
        job = Path(args.path)
        step = args.step if args.step is not None else -1
        if args.screenshot:
            screenshot(Result(job),step,args.screenshot,mode,field)
        else:
            from candle.studio import application, Studio
            app = application()
            win = Studio(job=job)
            win.playback.field.setCurrentIndex(win.playback.field.findData(field))
            win.playback.mode.setCurrentIndex(win.playback.mode.findData(mode))
            if win.playback.times:
                win.playback.seek(step % len(win.playback.times))
            win.show()
            app.exec()
        return

    if args.mode and args.mode not in Scene.MODES:
        parser.error("Use slice or band for legacy PVD input")
    args.mode = args.mode or "slice"
    args.step = args.step or 0
    path = resolve_path(args.path) if args.path else None
    if args.screenshot:
        if path is None:
            sys.exit("--screenshot needs a path.")
        run_screenshot(path, args.field, args.mode, args.step, args.screenshot, meshes=args.mesh)
    else:
        app, win, scene, plotter = run_gui(path, args.field, args.mode, args.step, args.mesh)
        app.exec()


if __name__ == "__main__":
    main()
