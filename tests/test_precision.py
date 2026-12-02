"""Check independent agreement, partial tiles, and refinement routing."""
import unittest
import numpy as np
from ct_reference import make_dataset, ramp_filter, NativeBackprojector
from precision_reference import PrecisionBackprojector, expand_tiles


class TestPrecision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_dataset(35, 90)
        cls.filtered = ramp_filter(cls.data["sinogram"], float(cls.data["detector_spacing"]))
        cls.engine = PrecisionBackprojector()

    def run_mode(self, mode, tolerance=1e-4):
        dx = float(self.data["pixel_spacing"])
        return self.engine.backproject(self.filtered, self.data["angles"], 35,
                                        dx, dx, mode, tile=8, tolerance=tolerance)

    def test_fp64_agrees_with_original_implementation(self):
        dx = float(self.data["pixel_spacing"])
        expected, _ = NativeBackprojector().backproject(self.filtered, self.data["angles"],
                                                        35, dx, dx, serial=True)
        actual, _, _, timing = self.run_mode("fp64")
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)
        self.assertEqual(timing["actual_threads"], 1)

    def test_tight_threshold_recomputes_partial_edge_tiles(self):
        expected, *_ = self.run_mode("fp64")
        actual, indicator, mask, _ = self.run_mode("selective", tolerance=0)
        self.assertTrue(np.all(mask))
        self.assertEqual(mask.shape, (5, 5))
        self.assertTrue(np.all(indicator >= 0))
        np.testing.assert_array_equal(actual, expected)

    def test_loose_threshold_keeps_original_fp32_values(self):
        expected, *_ = self.run_mode("fp32")
        actual, _, mask, _ = self.run_mode("selective", tolerance=1e6)
        self.assertFalse(np.any(mask))
        np.testing.assert_array_equal(actual, expected)

    def test_mixed_selection_uses_each_backend_on_its_assigned_pixels(self):
        low, *_ = self.run_mode("fp32")
        high, *_ = self.run_mode("fp64")
        _, indicator, _, _ = self.run_mode("selective", tolerance=1e6)
        # Pick a median tile maximum to force both execution paths.
        padded = np.pad(indicator, ((0, 5), (0, 5)))
        threshold = float(np.median(padded.reshape(5, 8, 5, 8).max(axis=(1, 3))))
        out, _, mask, _ = self.run_mode("selective", tolerance=threshold)
        selected = expand_tiles(mask, 35, 8)
        self.assertTrue(np.any(selected) and np.any(~selected))
        np.testing.assert_array_equal(out[selected], high[selected])
        np.testing.assert_array_equal(out[~selected], low[~selected])

    def test_rejects_invalid_tolerance(self):
        with self.assertRaises(ValueError):
            self.run_mode("selective", tolerance=float("nan"))


if __name__ == "__main__":
    unittest.main()
