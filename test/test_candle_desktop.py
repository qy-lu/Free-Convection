"""Optional native OpenGL / Qt integration check. Run on a desktop with a GPU."""

import os
import sys
import tempfile
import time
import traceback
import unittest
from pathlib import Path


@unittest.skipUnless(os.getenv("CANDLE_UI_TEST"), "set CANDLE_UI_TEST=cuda for the Qt workbench")
class Desktop(unittest.TestCase):
    def test_editor_worker_and_viewer(self):
        import numpy as np
        import pyvista as pv
        from PySide6 import QtCore as C
        from PySide6.QtTest import QTest

        from candle.case import DEFAULT_OUTPUT, load_scene, save_scene
        from candle.editor import SourceProfile
        from candle.geometry import import_mesh
        from candle.studio import Jobs, Studio, application
        from candle.viewer import rotation
        from candle.widgets import Choice

        app = application()
        app.setQuitOnLastWindowClosed(False)
        errors = []
        original_hook = sys.excepthook
        sys.excepthook = lambda *args: errors.append("".join(traceback.format_exception(*args)))
        self.addCleanup(setattr, sys, "excepthook", original_hook)
        win = Studio()
        win.error = lambda where, exc: errors.append(f"{where} {exc}")
        win.device = os.environ["CANDLE_UI_TEST"]
        win.setAttribute(C.Qt.WA_ShowWithoutActivating)
        win.setWindowOpacity(0.0)
        win.resize(1080, 720)
        win.show()
        QTest.qWait(200)

        def wait_idle():
            # Run the normal Qt event loop so the Python builder thread gets
            # the GIL between vectorised operations on large triangle arrays.
            loop = C.QEventLoop()
            timer = C.QTimer()
            timer.timeout.connect(loop.quit)
            timer.start(100)
            end = time.monotonic() + 240
            while win.busy and time.monotonic() < end:
                loop.exec()
            timer.stop()
            if win.busy:
                win.pause()
                self.fail("worker timeout")
            self.assertEqual(errors, [])
            QTest.qWait(100)

        def close():
            win.dirty = False
            win.close()
            QTest.qWait(100)

        self.addCleanup(close)
        DEFAULT_OUTPUT.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(prefix="qt-渲染-", dir=DEFAULT_OUTPUT) as tmp:
            dest = Path(tmp)
            win.output = dest
            box = pv.Cube(x_length=8, y_length=3, z_length=1).triangulate()
            for suffix in ["stl", "obj", "vtp", "ply"]:
                path = dest / f"曲面.{suffix}"
                box.save(path)
                self.assertEqual(import_mesh(path).shape, (12, 3, 3))
            same = pv.PolyData(
                np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                np.array([3, 0, 1, 2, 3, 2, 1, 0]),
            )
            same.save(dest / "both.vtp")
            self.assertEqual(len(import_mesh(dest / "both.vtp")), 1)
            win.camera("front")
            win.plot.renderer.SetWorldPoint(6.5, 0, 50.0, 1)
            win.plot.renderer.WorldToDisplay()
            x, y, _ = win.plot.renderer.GetDisplayPoint()
            self.assertEqual(win.view.pick(x, y), 0)
            size = win.plot.render_window.GetSize()
            QTest.mouseClick(
                win.plot,
                C.Qt.LeftButton,
                pos=C.QPoint(
                    round(x * win.plot.width() / size[0]),
                    round((size[1] - 1 - y) * win.plot.height() / size[1]),
                ),
            )
            self.assertEqual(win.objects.key, 0)
            win.objects.import_file(path=path)
            QTest.qWait(150)
            part = win.scene["meshes"][0]
            self.assertEqual(win.objects.key, part["id"])
            self.assertTrue(any(p.owner == part["id"] for _, p in win.view.solids))
            role = next(c for c in win.objects.findChildren(Choice) if c.isVisible())
            role.setCurrentIndex(role.findData("rotor"))
            self.assertEqual(part["role"], "rotor")
            QTest.qWait(120)
            win.camera("front")
            before = list(part["position_mm"])
            win.objects.place.click()
            QTest.mouseClick(win.plot, C.Qt.LeftButton, pos=win.plot.rect().center() + C.QPoint(46, -22))
            self.assertIsNone(win.place_vector)
            self.assertNotEqual(before[0], part["position_mm"][0])
            rotor = win.scene["rotor"]
            mat = rotation(rotor["pivot_mm"], np.deg2rad(rotor["initial_deg"]))
            self.assertAlmostEqual(
                (mat @ [*before, 1])[1], (mat @ [*part["position_mm"], 1])[1], delta=0.001
            )
            win.objects.add_heat()
            self.assertEqual(len(win.scene["sources"]), 2)
            win.objects.remove()
            self.assertEqual(len(win.scene["sources"]), 1)
            dialog = SourceProfile(win, win.scene["sources"][0])
            dialog.constant()
            dialog.add_row()
            dialog.accept()
            self.assertEqual(len(dialog.values), 2)
            win.scene["sources"][0]["profile"] = dialog.values
            win.scene["rotor"].update(initial_rpm=0, grip=1.95)
            win.scene["run"].update(duration_s=0.65, frame_s=0.05, checkpoint_s=0.2, stride=2)
            win.tabs.setCurrentIndex(1)
            win.environment.preset(64)
            win.settings.refresh()
            win.tabs.setCurrentIndex(2)
            save_scene(dest / "场景.candle", win.scene, win.assets)
            self.assertEqual(load_scene(dest / "场景.candle")[0], win.scene)
            win.start_button.click()
            self.assertTrue(win.busy)
            win.start_button.click()  # pause while the scene is still being sampled
            print("Queued pause", flush=True)
            wait_idle()
            self.assertEqual(win.end_kind, "PAUSED")
            first = win.result.rows[-1].time
            self.assertTrue(0 < first < 0.65)
            self.assertEqual(win.tabs.currentIndex(), 3)
            self.assertTrue(win.playback.resume.isEnabled())
            win.playback.resume.click()
            print("Queued resume", flush=True)
            wait_idle()
            self.assertEqual(win.end_kind, "COMPLETE")
            self.assertAlmostEqual(win.result.rows[-1].time, 0.65)
            self.assertLess(win.result.rows[-1].rpm, 0.0)
            self.assertEqual(len(Jobs(win).paths), 1)
            panel = win.playback
            self.assertLess(panel.rate.geometry().right(), panel.bar.width())
            for mode in ("slice", "iso", "arrows", "mesh", "volume"):
                panel.mode.setCurrentIndex(panel.mode.findData(mode))
                panel.seek(6)
                panel.seek(12)
                QTest.qWait(60)
                self.assertEqual(win.view.mode, mode)
                self.assertNotIn("失败", win.msg.text())
            for field in ("vertical", "temperature", "speed", "rise"):
                panel.field.setCurrentIndex(panel.field.findData(field))
                self.assertEqual(win.view.field, field)
                win.camera("perspective")
                QTest.qWait(45)
            panel.seek(0)
            panel.toggle()
            QTest.qWait(240)
            panel.stop()
            self.assertGreater(panel.index, 0)
            self.assertGreater(win.plot.screenshot(return_img=True).std(), 5)
            saved = dest / "角度.stl"
            win.result.geometry(3, "rotor").save(saved)
            self.assertGreater(len(import_mesh(saved)), 12)
            if os.getenv("CANDLE_VIDEO_TEST"):
                import av

                video = dest / "回放.mp4"
                panel.render_movie(video, 2, "rise")
                self.assertEqual(errors, [])
                with av.open(str(video)) as film:
                    self.assertEqual(len(film.streams.audio), 0)
                    self.assertEqual(sum(1 for _ in film.decode(video=0)), 10)
            win.start_button.click()
            self.assertEqual(win.tabs.currentIndex(), 2)
            win.dirty = False
            win.edit_result()
            self.assertEqual(len(win.assets), 1)
            self.assertEqual(win.tabs.currentIndex(), 0)
            win.objects.replace_rotor(win.scene["meshes"][0])
            self.assertFalse(win.scene["rotor"]["builtin"])
            self.assertEqual(win.scene["meshes"][0]["position_mm"], win.scene["rotor"]["pivot_mm"])
            QTest.qWait(120)
            self.assertEqual(errors, [])
            print(f"GPU workbench paused at {first:g} s and finished at {win.result.rows[-1].time:g} s")


if __name__ == "__main__":
    unittest.main()
