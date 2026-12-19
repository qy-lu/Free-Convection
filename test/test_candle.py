"""Geometry, file format, and reference measurement checks. Requires only NumPy."""

import json
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from candle.case import (
    estimated_bytes,
    example,
    load_scene,
    prepare,
    profile_rows,
    save_scene,
    solver_input,
    validate,
)
from candle.geometry import build_parts, markers, quadrature, transform
from candle.results import (
    Result,
    Sample,
    compare,
    last_time,
    reference,
    write_comparison,
)
from candle.runner import command


def imported_scene():
    scene = example()
    scene["grid"].update(cells=[32, 32, 48], spacing_mm=5.0)
    scene["stand"] = scene["rotor"]["builtin"] = False
    scene["sources"] = []
    scene["meshes"] = [
        dict(
            id="blade",
            name="侧翼",
            center=True,
            role="rotor",
            color="#336daa",
            scale=2,
            rotation_deg=[0.0, 0.0, 90.0],
            position_mm=[14, 0, 145],
            skin=0.04,
        )
    ]
    return scene, {"blade": np.array([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 5.0, 2.0]]])}


class Geometry(unittest.TestCase):
    def test_triangle_moments(self):
        triangle = np.array([[[0.0, 0.0, 0.0], [17.0, 1.0, 0.0], [0.0, 7.0, 2.0]]])
        points, normals, areas = quadrature(triangle, 1.5)
        self.assertLessEqual(areas.max(), 1.5**2)
        np.testing.assert_allclose(areas @ normals, 0.5 * np.cross([17.0, 1.0, 0.0], [0.0, 7.0, 2.0]))
        centroid = np.average(points, axis=0, weights=areas)
        np.testing.assert_allclose(centroid, triangle.mean(axis=(0, 1)))
        thin = np.array([[[0.0, 0.0, 0.0], [0.0, 0.01, 0.0], [100.0, 0.0, 0.0]]])
        points, normals, areas = quadrature(thin, 1.0)
        self.assertLess(len(points), 105)
        np.testing.assert_allclose(np.average(points, axis=0, weights=areas), thin[0].mean(axis=0))
        turned = transform(triangle, (1, 1, 1), (0, 0, 90), 2)
        np.testing.assert_allclose(turned[0, 1], [-1.0, 35.0, 1.0])

    def test_role_and_swept_clearance(self):
        scene, assets = imported_scene()
        mesh = scene["meshes"][0]

        def sample():
            return markers(scene, build_parts(scene, assets))

        points = sample()
        self.assertTrue(np.all(points[:, 7] == 1))
        self.assertLess(abs(points[:, 2]).max(), 0.0021)
        expected = np.linalg.norm(np.cross([20, 0, 0], [20, 10, 4])) * 0.5e-6
        self.assertAlmostEqual(float(points[:, 6].sum()) / expected, 1, places=5)
        mesh["role"] = "fixed"
        fixed = sample()
        self.assertTrue(np.all(fixed[:, 7] == 0))
        np.testing.assert_allclose(fixed[:, 2] - points[:, 2], 0.145)
        mesh["position_mm"] = [60, 55, 145]
        self.assertGreater(len(sample()), 0)
        mesh["role"] = "rotor"
        with self.assertRaises(ValueError):
            sample()
        mesh["role"] = "guide"
        self.assertEqual(sample().shape, (0, 9))

    def test_duplicate_facet_is_not_a_valid_zero_area_surface(self):
        with self.assertRaises(ValueError):
            quadrature(np.zeros((1, 3, 3)), 1)


class ScenesAndResults(unittest.TestCase):
    def test_input_units_and_heat_schedule(self):
        s = example()
        s["boundaries"][1] = dict(type="inlet", speed=0.12, temperature_c=42)
        s["sources"][0].update(
            position_mm=[1.0, 3.0, 50.0],
            power_w=12.0,
            profile=[[0.0, 0.0, 0.0, 0.0, 0.0], [3.0, 0.8, -1.0, 2.0, -4.0, 0.9, 1.2]],
        )
        validate(s, {})
        job = tomllib.loads(solver_input(s))
        self.assertAlmostEqual(job["pivot"][2], 0.145)
        self.assertAlmostEqual(job["inertia"], s["rotor"]["inertia_g_cm2"] * 1e-7)
        self.assertAlmostEqual(job["omega"], s["rotor"]["initial_rpm"] * np.pi / 30)
        self.assertEqual(job["face"][1], dict(kind=3, speed=0.12, temperature=20.0))
        self.assertTrue(np.isnan(job["face"][4]["temperature"]))
        self.assertEqual(list(profile_rows(s["sources"][0]))[0][-2:], [1.0, 1.0])
        np.testing.assert_allclose(job["source"][0]["knots"][1], [3, 9.6, 0, 0.005, 0.046, 0.9, 1.2])

    def test_rejected_cases(self):
        for key, invalid in (
            ("grid", dict(cells=[13, 64, 96])),
            ("air", dict(rho=0)),
            ("rotor", dict(inertia_g_cm2=0)),
            ("run", dict(stride=0)),
            ("run", dict(cfl=float("nan"))),
        ):
            s = example()
            s[key].update(invalid)
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(s, {})
        s = example()
        s["boundaries"] = [dict(type="inlet", speed=0.2)] * 6
        with self.assertRaises(ValueError):
            validate(s, {})
        for rows in ([[0, 1, 0, 0, 0], [0, 2, 0, 0, 0]], [[1, 1, 200, 0, 0]], [[1, 2, 0, 0, 0, 0, 0]]):
            s = example()
            s["sources"][0]["profile"] = rows
            with self.assertRaises(ValueError):
                validate(s, {})

    def test_standalone_scene(self):
        s, assets = imported_scene()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "转盘.candle"
            suffix = path.with_name(path.name + ".tmp")
            suffix.write_bytes(b"unrelated")
            save_scene(path, s, assets)
            self.assertEqual(suffix.read_bytes(), b"unrelated")
            loaded, models = load_scene(path)
            self.assertEqual(s, loaded)
            np.testing.assert_array_equal(models["blade"], assets["blade"])
            s["meshes"][0]["id"] = "missing"
            with self.assertRaises(ValueError):
                save_scene(path, s, assets)
            self.assertEqual(load_scene(path)[0], loaded)

    def test_extension_and_frozen_job(self):
        scene, assets = imported_scene()
        with tempfile.TemporaryDirectory() as tmp:
            job = prepare(scene, assets, tmp)
            before = (job / "scene.candle").read_bytes()
            with self.assertRaises(ValueError):
                save_scene(job / "scene.candle", scene, assets)
            self.assertEqual((job / "scene.candle").read_bytes(), before)
            with self.assertRaises(ValueError):
                command(job, resume=True, until=float("inf"))
            with patch("candle.case.shutil.disk_usage") as usage:
                usage.return_value.free = estimated_bytes(scene) + 128 * 1024**2
                with self.assertRaises(OSError):
                    command(job, resume=True, until=10000)
            self.assertFalse((job / "target_s").exists())
            self.assertEqual(last_time(job), 0)
            (job / "history.csv").write_bytes(
                b"header\n0,0,0,0,0,0,0,0,0,0,0\n1,0.35,2,0,0,0,0,0,0,0,0\n2,0."
            )
            self.assertEqual(last_time(job), 0.35)

    def test_independent_runs_and_frame_layout(self):
        s, assets = imported_scene()
        s["run"].update(stride=3, duration_s=0.2, frame_s=0.1, checkpoint_s=0.05)
        self.assertGreater(estimated_bytes(s), 0)
        with tempfile.TemporaryDirectory() as tmp:
            job = prepare(s, assets, tmp)
            self.assertNotEqual(job, prepare(s, assets, tmp))
            count = json.loads((job / "job.json").read_text(encoding="utf8"))["markers"]
            raw = np.fromfile(job / "markers.f32", dtype="<f4").reshape(9, count).T
            np.testing.assert_array_equal(raw, markers(s, build_parts(s, assets)))
            s["name"] = "编辑中的草稿"
            (job / "history.csv").write_text("header\n0,0,0,0,0,0,0,0,0,0,0\n1,0.0")
            res = Result(job)
            self.assertNotEqual(res.scene["name"], s["name"])
            self.assertEqual(len(res.rows), 1)
            self.assertEqual(res.dims, (11, 11, 16))
            raw = np.zeros((4, *res.dims[::-1]), dtype="<f2")
            raw[0, 2, 3, 7] = 42.0
            raw[1:3] = np.array([3, 4])[:, None, None, None]
            path = job / "frames/00000000.f16"
            raw.tofile(path)
            self.assertIsInstance(res.frame(0), np.memmap)
            self.assertEqual(res.field(0, "temperature")[2, 3, 7], s["air"]["ambient_c"] + 42)
            np.testing.assert_array_equal(res.field(0, "speed"), 5.0)
            (job / "target_s").write_text("1.5")
            res.refresh()
            self.assertEqual(res.target, 1.5)
            path.write_bytes(b"incomplete")
            with self.assertRaises(ValueError):
                res.frame(0)

    def test_live_log_append_and_rewind(self):
        scene, assets = imported_scene()
        with tempfile.TemporaryDirectory() as tmp:
            job = prepare(scene, assets, tmp)
            log = job / "history.csv"
            first = b"header\n0,0,0,0,0,0,0,0,0,0,0\n"
            log.write_bytes(first + b"1,0.1,")
            res = Result(job)
            self.assertEqual(len(res.rows), 1)
            initial = res.rows[0]
            with log.open("ab") as stream:
                stream.write(b"1,0,3,0,0,0,0,0,0\n")
            res.refresh()
            self.assertIs(initial, res.rows[0])
            self.assertEqual(res.rows[1].rpm, 3)
            log.write_bytes(first)
            res.refresh()
            self.assertEqual(res.rows, [initial])
            with self.assertRaises(ValueError):
                write_comparison(log, np.zeros((1, 5)))
            self.assertEqual(log.read_bytes(), first)

    def test_reference_tracks_turn_intervals(self):
        turns = reference()
        self.assertEqual(turns.shape, (51, 3))
        np.testing.assert_allclose(turns[:, 2], 60 / np.diff(turns[:, :2], axis=1)[:, 0], atol=6e-5)
        # Nonuniform frame cadence and a constant 12 rpm. Use integrated
        # angles, independent of stored instantaneous rpm.
        rows = [
            Sample(i, t, 0, 0.25 - t * 0.4 * np.pi, 0, 0, 0, 0, 0, 0, 0)
            for i, t in enumerate([0.0, 1.0, 2.2, 9.8, 25.0, 38.0, 64.3])
        ]
        metrics, tab = compare(rows)
        np.testing.assert_allclose(tab[:, 3], 12.0)
        self.assertEqual(metrics["observed_turns"], 11)
        with self.assertRaises(ValueError):
            compare(rows[:2])


if __name__ == "__main__":
    unittest.main()
