"""Tests of physics, coordinates, normalization, and native agreement."""
import unittest
import numpy as np
from scipy.integrate import trapezoid
from ct_reference import (analytic_project, load_ellipses, make_dataset,
                          NativeBackprojector, pixel_grid, reconstruct,
                          validate_dataset)


class TestNumerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = NativeBackprojector()

    def test_uniform_disk_chord_length(self):
        radius = 0.61
        detectors = np.linspace(-1, 1, 501)
        actual = analytic_project(np.array([[1, radius, radius, 0, 0, 0]]),
                                  np.array([0, 0.3, 1.7]), detectors)
        expected = 2*np.sqrt(np.maximum(radius**2-detectors**2, 0))
        np.testing.assert_allclose(actual, np.tile(expected, (3, 1)), atol=1e-14)

    def test_projection_mass_equals_ellipse_integral(self):
        # Conservation of integrated density is independent of reconstruction.
        ellipses = load_ellipses()
        angles = np.array([0, 0.23, 1.2, 2.8])
        detectors = np.linspace(-1.5, 1.5, 20001)
        actual = trapezoid(analytic_project(ellipses, angles, detectors), detectors, axis=1)
        expected = np.sum(ellipses[:, 0] * np.pi * ellipses[:, 1] * ellipses[:, 2])
        np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=5e-5)

    def test_disk_normalization(self):
        data = make_dataset(128, 360, np.array([[1, 0.6, 0.6, 0, 0, 0]]))
        out, _ = reconstruct(data, "serial_cpp", native=self.native)
        x, y = pixel_grid(128)
        core = x*x+y*y < 0.4**2
        self.assertLess(abs(float(out[core].mean()) - 1.0), 0.025)

    def test_off_center_disk_location(self):
        data = make_dataset(128, 360, np.array([[1, 0.2, 0.2, 0.3, -0.25, 0]]))
        out, _ = reconstruct(data, "serial_cpp", native=self.native)
        x, y = pixel_grid(128)
        support = out > 0.5
        self.assertLess(abs(float(x[support].mean())-0.3), 0.015)
        self.assertLess(abs(float(y[support].mean())+0.25), 0.015)

    def test_cpp_and_openmp_agree_with_numpy(self):
        data = make_dataset(64, 90)
        reference, _ = reconstruct(data)
        for backend, threads in [("serial_cpp", 1), ("openmp", 1), ("openmp", 2), ("openmp", 4)]:
            with self.subTest(backend=backend, threads=threads):
                actual, _ = reconstruct(data, backend, threads, self.native)
                np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=1e-10)

    def test_reject_wrong_geometry(self):
        data = make_dataset(32, 30)
        data["geometry"] = np.asarray("fan_beam")
        with self.assertRaises(ValueError):
            validate_dataset(data)

    def test_legacy_native_wrapper_rejects_nonfinite_spacing(self):
        filtered=np.zeros((30,47))
        theta=np.arange(30)*np.pi/30
        for dx,ds in [(np.nan,.1),(.1,np.nan),(np.inf,.1)]:
            with self.assertRaises(ValueError):
                self.native.backproject(filtered,theta,32,dx,ds)

    def test_reject_duplicate_or_partial_angle_coverage(self):
        for angles in [np.linspace(0, np.pi, 30), np.linspace(0, np.pi/2, 30)]:
            data = make_dataset(32, 30)
            data["angles"] = angles
            with self.assertRaises(ValueError):
                validate_dataset(data)

    def test_serialized_dataset_roundtrip(self):
        import tempfile
        from pathlib import Path
        data = make_dataset(32, 30)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"sample.npz"
            np.savez_compressed(path, **data)
            with np.load(path, allow_pickle=False) as archive:
                restored = {name: archive[name] for name in archive.files}
            self.assertTrue(validate_dataset(restored)["readable"])
            np.testing.assert_array_equal(data["sinogram"], restored["sinogram"])


if __name__ == "__main__":
    unittest.main()
