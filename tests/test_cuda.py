import unittest
import numpy as np
from ct_reference import make_dataset
from ct_pipeline import reconstruct
from ct_cuda import status,reconstruct_cuda


@unittest.skipUnless(status()["available"],"CUDA hardware/CuPy unavailable")
class TestCUDA(unittest.TestCase):
    def test_fp64_and_fp32_match_cpu_with_declared_tolerances(self):
        data=make_dataset(35,90)
        for mode,atol in [("fp64",1e-10),("fp32",1e-4)]:
            image,_,_=reconstruct_cuda(data,mode)
            reference,_,_=reconstruct(data,"fp64",0)
            np.testing.assert_allclose(image,reference,rtol=0,atol=atol)
            self.assertEqual(image.dtype,np.float64 if mode=="fp64" else np.float32)

    def test_refinement_handles_partial_tiles(self):
        data=make_dataset(35,90)
        reference,_,_=reconstruct_cuda(data,"fp64")
        image,_,_=reconstruct_cuda(data,"sampled",tile=8,tolerance=0)
        np.testing.assert_array_equal(image,reference)


if __name__=="__main__":unittest.main()
