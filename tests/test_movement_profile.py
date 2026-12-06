"""Exercise the study CLIs with small real captures and nondefault settings."""
import gzip
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/compiler-scheduling/2026-11-12-movement-profile"


class MovementProfile(unittest.TestCase):
    def setUp(self):
        (ROOT / "build").mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "build")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.captures = self.base / "captures"
        self.captures.mkdir()
        fixture = json.loads((ROOT / "engine/tests/fixtures/compiler-matmul.json").read_text())
        for phase in ("prefill", "decode"):
            fixture["metadata"]["phase"] = phase
            with gzip.open(self.captures / f"{phase}.json.gz", "wt") as handle:
                json.dump(fixture, handle)
        self.run = self.base / "run"

    def cli(self, script, *args):
        return subprocess.run([sys.executable, str(STUDY / script), *map(str, args)],
                              cwd=ROOT, text=True, capture_output=True)

    def sweep(self, budget=4096):
        result = self.cli("sweep.py", "--captures", self.captures, "--tile", "2,1,3",
                          "--sram-bytes", budget, "--output", self.run)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads((self.run / "summary.json").read_text())

    def test_nondefault_settings_and_overwrite_protection(self):
        summary = self.sweep()
        self.assertEqual(summary["target"]["tile_k"], 3)
        self.assertTrue(all(row["fits_budget"] for row in summary["rows"]))
        original = (self.run / "summary.json").read_bytes()
        result = self.cli("sweep.py", "--output", self.run)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual((self.run / "summary.json").read_bytes(), original)
        result = self.cli("verify_cli.py", self.run)
        self.assertEqual(result.returncode, 0, result.stderr)
        raw = json.loads(next((self.run / "cli").glob("*.json")).read_text())
        self.assertEqual(raw["tiles"]["tile_n"], 1)
        self.assertEqual(raw["tiles"]["tile_k"], 3)
        self.assertEqual(raw["target"]["sram_bytes"], 4096)
        verified = (self.run / "cli_verification.json").read_bytes()
        self.assertNotEqual(self.cli("verify_cli.py", self.run).returncode, 0)
        self.assertEqual((self.run / "cli_verification.json").read_bytes(), verified)

    def test_unfit_budget_is_not_reported_as_fitting(self):
        summary = self.sweep(512)
        self.assertTrue(all(not row["fits_budget"] for row in summary["rows"]))
        result = self.cli("verify_cli.py", self.run)
        self.assertEqual(result.returncode, 0, result.stderr)
        verified = json.loads((self.run / "cli_verification.json").read_text())
        self.assertTrue(all(not row["fits_selected_budget"] for row in verified["rows"]))

    def test_changed_capture_is_rejected(self):
        self.sweep()
        (self.captures / "decode.json.gz").write_bytes(b"changed")
        result = self.cli("verify_cli.py", self.run)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("capture changed", result.stderr)
        self.assertFalse((self.run / "cli").exists())

    def test_output_outside_build_is_rejected(self):
        result = self.cli("sweep.py", "--output", ROOT / "research/should-not-exist")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("inside build/", result.stderr)
        self.assertFalse((ROOT / "research/should-not-exist").exists())

    def test_default_output_is_fresh_for_each_run(self):
        spec = importlib.util.spec_from_file_location("movement_study", STUDY / "sweep.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.OUTPUT = self.base / "generated"
        first, second = module.new_output(), module.new_output()
        self.assertNotEqual(first, second)
        self.assertTrue(first.is_dir() and second.is_dir())


if __name__ == "__main__":
    unittest.main()
