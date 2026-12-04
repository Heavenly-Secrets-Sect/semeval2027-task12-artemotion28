"""Deadline / job-clock / partial-zip helpers (harness.py) and the run_kaggle.sh contract (syntax, T0 first)."""
import os
import subprocess
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from artemotion import harness

REPO = Path(__file__).resolve().parents[1]


class DeadlineTest(unittest.TestCase):
    def test_hard_stop_is_t0_plus_budget_minus_margin(self):
        self.assertEqual(harness.hard_stop(t0=1000.0, budget=9), 1000.0 + 7.75 * 3600)
        with mock.patch.dict(os.environ, {"SESSION_T0": "500", "BUDGET_HOURS": "9", "HARD_STOP": ""}):
            self.assertEqual(harness.hard_stop(), 500 + 7.75 * 3600)
        with mock.patch.dict(os.environ, {"HARD_STOP": "12345"}):
            self.assertEqual(harness.hard_stop(), 12345.0)

    def test_check_deadline_raises_inside_margin(self):
        now = time.time()
        self.assertGreater(harness.check_deadline(60, now=now, stop=now + 600), 500)
        with self.assertRaises(harness.Deadline):
            harness.check_deadline(600, now=now, stop=now + 300)


class JobClockTest(unittest.TestCase):
    def test_prior_times_safety_then_measured_max_including_failures(self):
        with tempfile.TemporaryDirectory() as t:
            ck = harness.JobClock(Path(t) / "jt.jsonl", {"ft_text": 1000})
            self.assertAlmostEqual(ck.estimate("ft_text"), 1300)
            self.assertAlmostEqual(ck.estimate("unknown"), 0)
            ck.record("ft_text", 800, ok=True)
            self.assertAlmostEqual(ck.estimate("ft_text"), 1300)      # prior still larger
            ck.record("ft_text", 2000, ok=False, note="failed late")  # a FAILED job must raise the estimate
            self.assertAlmostEqual(ck.estimate("ft_text"), 2600)
            # a second process sees the same records (append-only file)
            self.assertAlmostEqual(harness.JobClock(Path(t) / "jt.jsonl").estimate("ft_text"), 2600)

    def test_can_start_respects_hard_stop(self):
        with tempfile.TemporaryDirectory() as t:
            ck = harness.JobClock(Path(t) / "jt.jsonl", {"job": 1000})
            self.assertTrue(ck.can_start("job", now=0, stop=1301))
            self.assertFalse(ck.can_start("job", now=0, stop=1299))

    def test_corrupt_line_is_ignored(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "jt.jsonl"
            p.write_text('{"kind": "a", "secs": 10}\nnot json\n')
            self.assertAlmostEqual(harness.JobClock(p).estimate("a"), 13)


class ZipTest(unittest.TestCase):
    def _tree(self, t):
        src = Path(t) / "pack"
        (src / "cv" / "arm").mkdir(parents=True)
        (src / "cv" / "arm" / "s42_f0.npz").write_bytes(b"x" * 100)
        (src / "cv" / "arm" / "s42_f1.npz.tmp.npz").write_bytes(b"partial write")
        (src / "weights.safetensors").write_bytes(b"w")
        (src / "emb.npy").write_bytes(b"e")
        (src / "report.json").write_text("{}")
        log = Path(t) / "session.log"
        log.write_text("log line\n")
        return src, log

    def test_partial_zip_is_atomic_and_keeps_results_only(self):
        with tempfile.TemporaryDirectory() as t:
            src, log = self._tree(t)
            out = Path(t) / "out"
            with mock.patch.dict(os.environ, {"STAGE": "c9", "SESSION": "3", "CI_OUTPUT_DIR": str(out)}):
                n = harness.partial_zip(src, [log])
                names = zipfile.ZipFile(out / "c9_s3_partial.zip").namelist()
            self.assertEqual(n, 3)
            self.assertEqual(sorted(names), ["cv/arm/s42_f0.npz", "report.json", "session.log"])
            self.assertEqual([p.name for p in out.iterdir()], ["c9_s3_partial.zip"])  # no temp file left behind

    def test_final_zip_replaces_partial(self):
        with tempfile.TemporaryDirectory() as t:
            src, log = self._tree(t)
            out = Path(t) / "out"
            with mock.patch.dict(os.environ, {"STAGE": "c9", "SESSION": "3", "CI_OUTPUT_DIR": str(out)}):
                harness.partial_zip(src, [log])
                harness.final_zip(src, "c9_s3.zip", [log])
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["c9_s3.zip"])

    def test_partial_zip_never_raises(self):
        with tempfile.TemporaryDirectory() as t:
            blocker = Path(t) / "file"
            blocker.write_text("x")
            with mock.patch.dict(os.environ, {"STAGE": "c9", "SESSION": "1"}):
                self.assertEqual(harness.partial_zip(Path(t), [], out=blocker / "sub"), -1)

    def test_heartbeat_line(self):
        with tempfile.TemporaryDirectory() as t:
            with mock.patch.dict(os.environ, {"SESSION_T0": str(time.time() - 3600), "BUDGET_HOURS": "9", "HARD_STOP": ""}):
                line = harness.heartbeat("x", Path(t) / "h.log", 2, 5)
            self.assertIn("elapsed 1.00h", line)
            self.assertIn("left 6.75h", line)
            self.assertIn("jobs 2/5", line)
            self.assertTrue((Path(t) / "h.log").read_text().strip().endswith("| x"))


class RunScriptTest(unittest.TestCase):
    def test_syntax_and_t0_is_first(self):
        subprocess.run(["bash", "-n", str(REPO / "run_kaggle.sh")], check=True)
        lines = [l for l in (REPO / "run_kaggle.sh").read_text().splitlines() if l.strip() and not l.startswith("#")]
        self.assertTrue(lines[0].startswith('export SESSION_T0='), lines[0])
        text = (REPO / "run_kaggle.sh").read_text()
        for needle in ("timeout --signal=TERM --kill-after=300", "setsid", "HARD_STOP", "_partial.zip", "_FAILED.zip"):
            self.assertIn(needle, text)
        self.assertNotIn("\n    wait || true", text)   # no unbounded wait on background jobs

    def test_manifest_budget(self):
        y = (REPO / "kaggle-run.yml").read_text()
        import re
        b = float(re.search(r"^budget_hours:\s*([0-9.]+)", y, re.M).group(1))
        self.assertLessEqual(b, 11.5)   # bot max (Kaggle limit b + 0.5 h); HARD_STOP = T0 + b - 1.25 h
        self.assertGreaterEqual(b, 9)


if __name__ == "__main__":
    unittest.main()
