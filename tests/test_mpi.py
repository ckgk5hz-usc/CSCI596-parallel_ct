import unittest
import numpy as np
from ct_reference import make_dataset
from ct_pipeline import reconstruct
from ct_mpi import available,reconstruct_mpi


@unittest.skipUnless(available(),"Optional MPI executable is not built")
class TestMPI(unittest.TestCase):
    def test_uneven_row_partition_matches_serial_in_both_precisions(self):
        data=make_dataset(35,60)
        for mode in ["fp32","fp64"]:
            with self.subTest(mode=mode):
                expected,_,_=reconstruct(data,mode,0)
                image,record=reconstruct_mpi(data,mode,2)
                np.testing.assert_array_equal(image,expected)
                self.assertEqual(record["ranks"],2)
                self.assertEqual(image.dtype,expected.dtype)


if __name__=="__main__":unittest.main()
