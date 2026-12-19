"""Opt-in test with a real worker process. Kill only the child started here."""

import os
import subprocess
import tempfile
import unittest

from candle.case import DEFAULT_OUTPUT, ROOT, example, prepare
from candle.results import Result
from candle.runner import command


@unittest.skipUnless(os.getenv("CANDLE_WORKER_TEST"), "set CANDLE_WORKER_TEST=cuda or cpu")
class Interruption(unittest.TestCase):
    def test_restart_after_kill(self):
        DEFAULT_OUTPUT.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=DEFAULT_OUTPUT, prefix="restart-续算-") as folder:
            scene = example()
            scene["grid"].update(cells=[64, 64, 96], spacing_mm=2.5)
            scene["rotor"].update(initial_rpm=0, grip=1.95)
            scene["sources"][0]["profile"] = [[0, 1, 0, 0, 0]]
            scene["run"].update(duration_s=1.15, checkpoint_s=0.2, frame_s=0.05, dt_max_ms=0.6, stride=2)
            job = prepare(scene, {}, folder)

            def cmd(**options):
                return command(job, cpu=os.getenv("CANDLE_WORKER_TEST") == "cpu", **options)

            common = dict(
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            with subprocess.Popen(cmd(), **common) as process:
                log = []
                for line in process.stdout:
                    log.append(line)
                    if line.startswith("FRAME 7,"):
                        process.kill()
                        break
                self.assertNotEqual(process.wait(timeout=60), 0, "".join(log))
                self.assertIn("FRAME 7,", "".join(log))
            previous = Result(job)
            self.assertGreater(previous.rows[-1].time, 0.2)
            saved = (job / "frames" / "00000004.f16").read_bytes()
            # Simulate a partially written line and an interrupted checkpoint.
            with (job / "history.csv").open("ab") as file:
                file.write(b"8,0.400")
            (job / "restart_0.chk.part").write_bytes(b"interrupted")
            second = subprocess.run(cmd(resume=True), timeout=240, **common)
            self.assertEqual(second.returncode, 0, second.stdout[-1600:])
            self.assertIn("RESUMED ", second.stdout)
            resumed = float(second.stdout.split("RESUMED ")[-1].split()[0])
            self.assertGreaterEqual(resumed, 0.2 - 1e-8)
            self.assertLess(resumed, 1.15)
            self.assertIn("COMPLETE", second.stdout)
            result = Result(job)
            self.assertEqual(len(result.rows), 24)
            self.assertEqual(result.rows[-1].time, 1.15)
            self.assertLess(result.rows[-1].rpm, -0.01)
            self.assertEqual((job / "frames" / "00000004.f16").read_bytes(), saved)
            self.assertFalse((job / "solver.pid").exists())
            for i in range(len(result.rows)):
                self.assertEqual(result.frame(i).shape, (4, 48, 32, 32))
            print(
                f"Interrupted at {previous.rows[-1].time:.3f} s, "
                f"restored {resumed:.3f} s, finished {result.rows[-1].time:.3f} s, "
                f"{result.rows[-1].rpm:.3f} rpm"
            )


if __name__ == "__main__":
    unittest.main()
