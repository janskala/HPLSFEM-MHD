import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import scaling


class ScalingTest(unittest.TestCase):
    def test_rejects_nonfinite_step_after_refinement(self):
        finite = "l. it.: 1 s. it.:43 dt=0.003 vmax=2 Etamax=0.001 lin update=0.04"
        invalid = "l. it.: 1 s. it.:0 dt=0.625 vmax=0 Etamax=0.001 lin update=-inf"
        scaling.validate_step_diagnostics(finite, 1)
        with self.assertRaises(ValueError):
            scaling.validate_step_diagnostics(finite + "\n" + invalid, 2)
        with self.assertRaises(ValueError):
            scaling.validate_step_diagnostics(finite, 2)

    def test_requires_output_and_refinement(self):
        line = ("SCALING_TIMING integration=2 assembly=1 solver=0.5 refinement=0.2 "
                "output=0.1 steps=5 outputs=1 refinements=1 h5=1 initial_output=1 "
                "initial_cells=16 initial_dofs=275 final_cells=64 final_dofs=891 "
                "final_time=0.1")
        self.assertEqual(scaling.parse_timing(line)["steps"], 5)
        for invalid in (line.replace("outputs=1", "outputs=0"),
                        line.replace("refinements=1", "refinements=0"),
                        line.replace("h5=1", "h5=0"),
                        line.replace("integration=2", "integration=nan")):
            with self.assertRaises(ValueError):
                scaling.parse_timing(invalid)

    def test_mpi_scaling(self):
        program = os.environ.get("HPLSFEM_TEST_PROGRAM")
        if not program:
            self.skipTest("HPLSFEM_TEST_PROGRAM is not set")
        directory = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as tmp:
            result_dir = Path(tmp) / "benchmark"
            command = [sys.executable, str(directory / "scaling.py"),
                       "--program", program, "--parameters",
                       str(directory / "scaling.prm"), "--output",
                       str(result_dir), "--max-ranks", "2"]
            subprocess.run(command, check=True, timeout=120)
            with (result_dir / "summary.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(row["ranks"]) for row in rows], [1, 2])
            baseline = float(rows[0]["integration"])
            for row in rows:
                rank = int(row["ranks"])
                self.assertGreater(int(row["outputs"]), 0)
                self.assertGreater(int(row["refinements"]), 0)
                self.assertGreater(int(row["final_cells"]), int(row["initial_cells"]))
                self.assertAlmostEqual(float(row["speedup"]),
                                       baseline / float(row["integration"]))
                self.assertAlmostEqual(float(row["efficiency"]),
                                       float(row["speedup"]) / rank)
                self.assertEqual(int(row["steps"]), int(rows[0]["steps"]))
                self.assertGreaterEqual(float(row["final_time"]), 0.1)
                self.assertLess(float(row["final_time"]), 0.11)


if __name__ == "__main__":
    unittest.main()
