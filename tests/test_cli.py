from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from ct_reference import ROOT


class TestCLI(unittest.TestCase):
    def test_output_extension_is_checked_before_creating_files(self):
        for name in ["result","result.NPZ"]:
            with self.subTest(name=name),tempfile.TemporaryDirectory() as folder:
                target=Path(folder)/name
                run=subprocess.run([sys.executable,str(ROOT/"scripts/reconstruct.py"),
                    "--size","32","--output",str(target)],capture_output=True,text=True,timeout=30)
                self.assertNotEqual(run.returncode,0)
                self.assertIn("--output must end in .npz",run.stderr)
                self.assertEqual(list(Path(folder).iterdir()),[])

    def test_saved_reconstruction_really_contains_float32_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/"result.npz"
            run=subprocess.run([sys.executable,str(ROOT/"scripts/reconstruct.py"),
                "--size","32","--views","90","--mode","fp32","--threads","2",
                "--compare","--output",str(target)],capture_output=True,text=True,timeout=30)
            self.assertEqual(run.returncode,0,run.stderr)
            with np.load(target,allow_pickle=False) as data:
                self.assertEqual(data["image"].dtype,np.float32)
            self.assertTrue(target.with_suffix(".json").is_file())


if __name__=="__main__":unittest.main()
