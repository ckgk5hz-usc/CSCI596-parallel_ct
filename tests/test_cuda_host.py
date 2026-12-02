import subprocess
import unittest
from ct_reference import ROOT


class TestCUDAHostMapping(unittest.TestCase):
    def test_full_and_partial_tile_mapping(self):
        binary=ROOT/"build/cuda_host_harness"
        if not binary.exists():self.skipTest("Build through make test")
        result=subprocess.run([str(binary)],capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)


if __name__=="__main__":unittest.main()
