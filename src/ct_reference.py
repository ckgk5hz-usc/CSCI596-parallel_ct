"""Parallel-beam phantom generation, ramp filtering, and NumPy FBP reference.

Arrays use [angle, detector] order. Coordinates use x right and y up. All
arithmetic is float64. The projector integrates ellipses analytically rather
than applying the inverse algorithm to a rasterized input.
"""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_ellipses(path: Path | None = None) -> np.ndarray:
    path = path or ROOT / "data/config/ellipse_head.json"
    return np.asarray(json.loads(path.read_text())["ellipses"], dtype=np.float64)


def pixel_grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    if size < 8:
        raise ValueError("Image size must be at least 8")
    axis = (np.arange(size, dtype=np.float64) + 0.5) * (2.0 / size) - 1.0
    return np.meshgrid(axis, -axis)


def rasterize(ellipses: np.ndarray, size: int) -> np.ndarray:
    x, y = pixel_grid(size)
    out = np.zeros((size, size), dtype=np.float64)
    for amplitude, a, b, x0, y0, degrees in ellipses:
        phi = np.deg2rad(degrees)
        u = (x - x0) * np.cos(phi) + (y - y0) * np.sin(phi)
        v = -(x - x0) * np.sin(phi) + (y - y0) * np.cos(phi)
        out += amplitude * ((u / a) ** 2 + (v / b) ** 2 <= 1.0)
    return out


def analytic_project(ellipses: np.ndarray, angles: np.ndarray,
                     detectors: np.ndarray) -> np.ndarray:
    """Exact line integrals of an additive collection of constant ellipses."""
    theta = np.asarray(angles, dtype=np.float64)[:, None]
    s = np.asarray(detectors, dtype=np.float64)[None, :]
    out = np.zeros((len(angles), len(detectors)), dtype=np.float64)
    for amplitude, a, b, x0, y0, degrees in ellipses:
        phi = np.deg2rad(degrees)
        radius = np.sqrt((a * np.cos(theta - phi)) ** 2
                         + (b * np.sin(theta - phi)) ** 2)
        offset = x0 * np.cos(theta) + y0 * np.sin(theta)
        relative = (s - offset) / radius
        out += (2.0 * amplitude * a * b / radius
                * np.sqrt(np.maximum(1.0 - relative ** 2, 0.0)))
    return out


def make_dataset(size: int, views: int = 360,
                 ellipses: np.ndarray | None = None) -> dict:
    if not isinstance(size, (int, np.integer)) or not 8 <= size <= 16384:
        raise ValueError("Image width must be an integer between 8 and 16384")
    if not isinstance(views, (int, np.integer)) or not 2 <= views <= 1_000_000:
        raise ValueError("View count must be an integer between 2 and 1000000")
    dx = 2.0 / size
    count = 2 * int(np.ceil(np.sqrt(2) / dx)) + 1
    if views * count > np.iinfo(np.int32).max:
        raise ValueError("Sinogram exceeds the supported indexing range")
    detectors = (np.arange(count) - count // 2) * dx
    angles = np.arange(views, dtype=np.float64) * np.pi / views
    ellipses = load_ellipses() if ellipses is None else np.asarray(ellipses)
    if (ellipses.ndim != 2 or ellipses.shape[1] != 6 or not len(ellipses)
            or np.iscomplexobj(ellipses) or not np.isfinite(ellipses).all()
            or np.any(ellipses[:, 1:3] <= 0)):
        raise ValueError("Ellipses need six finite real parameters and positive semiaxes")
    return {"image": rasterize(ellipses, size),
            "sinogram": analytic_project(ellipses, angles, detectors),
            "angles": angles, "detectors": detectors,
            "pixel_spacing": np.asarray(dx), "detector_spacing": np.asarray(dx),
            "ellipses": ellipses,
            "geometry": np.asarray("2d_parallel_beam"),
            "data_kind": np.asarray("synthetic_analytic_line_integrals")}


def validate_dataset(data: dict) -> dict:
    required = {"image", "sinogram", "angles", "detectors", "pixel_spacing",
                "detector_spacing", "geometry"}
    if not required.issubset(data):
        raise ValueError("Missing dataset fields: " + ", ".join(sorted(required - data.keys())))
    image, sino = data["image"], data["sinogram"]
    angles, detectors = data["angles"], data["detectors"]
    for name in ["image", "sinogram", "angles", "detectors"]:
        if not isinstance(data[name], np.ndarray) or data[name].dtype not in (
                np.dtype("float32"), np.dtype("float64")):
            raise ValueError(f"{name} must be a real float32 or float64 array")
        if not np.all(np.isfinite(data[name])):
            raise ValueError(f"Non-finite values in {name}")
    if image.ndim != 2 or image.shape[0] != image.shape[1]:
        raise ValueError("Expected square 2D image")
    if not 8 <= image.shape[0] <= 16384:
        raise ValueError("Image width must be between 8 and 16384")
    if angles.ndim != 1 or detectors.ndim != 1 or len(detectors)<2:
        raise ValueError("Expected one-dimensional angle and detector coordinates")
    if angles.dtype not in (np.dtype('float32'),np.dtype('float64')) or detectors.dtype not in (np.dtype('float32'),np.dtype('float64')):
        raise ValueError("Geometry coordinates must use float32 or float64 arrays")
    if sino.shape != (len(angles), len(detectors)):
        raise ValueError("Sinogram dimensions disagree with geometry")
    if max(sino.shape) > 1_000_000 or sino.size > np.iinfo(np.int32).max:
        raise ValueError("Sinogram exceeds the supported indexing range")
    for name in ("pixel_spacing", "detector_spacing"):
        value = np.asarray(data[name])
        if value.ndim != 0 or value.dtype.kind != "f" or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive real scalar")
    if len(angles) < 2 or not np.all(np.diff(angles) > 0):
        raise ValueError("Angles must increase")
    angle_tolerance=max(1e-12,8*np.finfo(angles.dtype).eps*np.pi)
    if not np.allclose(np.diff(angles.astype(np.float64)), np.pi / len(angles), rtol=0, atol=angle_tolerance):
        raise ValueError("This implementation requires uniform full 180-degree coverage")
    if abs(angles[0]) > angle_tolerance or angles[-1] >= np.pi:
        raise ValueError("Expected angles in [0, pi), with no duplicate endpoint")
    ds = float(data["detector_spacing"])
    detector_tolerance=max(1e-12,8*np.finfo(detectors.dtype).eps*max(1,float(np.max(np.abs(detectors)))))
    if not np.isfinite(ds) or ds <= 0 or not np.all(np.diff(detectors)>0) or not np.allclose(np.diff(detectors.astype(np.float64)), ds,rtol=0,atol=detector_tolerance):
        raise ValueError("Detectors must be uniformly spaced with positive spacing")
    expected = (np.arange(len(detectors)) - (len(detectors)-1)/2) * ds
    if not np.allclose(detectors, expected, rtol=0, atol=detector_tolerance):
        raise ValueError("Expected centered detector coordinates")
    if not np.isclose(float(data["pixel_spacing"]), 2.0 / image.shape[0]):
        raise ValueError("Expected field of view [-1,1] in each image dimension")
    if str(data["geometry"]) != "2d_parallel_beam":
        raise ValueError("Only 2D parallel-beam data are supported")
    return {"shape": list(image.shape), "sinogram_shape": list(sino.shape),
            "dtype": str(sino.dtype), "all_finite": True,
            "image_range": [float(image.min()), float(image.max())],
            "sinogram_range": [float(sino.min()), float(sino.max())],
            "geometry": str(data["geometry"]), "readable": True}


def ramp_filter(sinogram: np.ndarray, spacing: float) -> np.ndarray:
    """Zero-padded frequency-domain |frequency| filter, cycles per unit.

    This continuous-frequency discretization uses pi / n_angles for the
    backprojection weight. It has no fitted intensity rescaling.
    """
    count = sinogram.shape[1]
    length = 1 << int(np.ceil(np.log2(2 * count)))
    frequency = np.fft.rfftfreq(length, d=spacing)
    transformed = np.fft.rfft(sinogram, n=length, axis=1)
    return np.ascontiguousarray(
        np.fft.irfft(transformed * frequency[None, :], n=length, axis=1)[:, :count])


def numpy_backproject(filtered: np.ndarray, angles: np.ndarray,
                      size: int, pixel_spacing: float,
                      detector_spacing: float) -> np.ndarray:
    # pixel_spacing is part of the interface; this project fixes a [-1,1] FOV.
    if not np.isclose(pixel_spacing, 2.0 / size):
        raise ValueError("Unexpected pixel spacing")
    x, y = pixel_grid(size)
    detector = (np.arange(filtered.shape[1]) - (filtered.shape[1]-1)/2) * detector_spacing
    image = np.zeros((size, size), dtype=np.float64)
    for row, angle in zip(filtered, angles, strict=True):
        coordinate = x * np.cos(angle) + y * np.sin(angle)
        image += np.interp(coordinate.ravel(), detector, row,
                           left=0.0, right=0.0).reshape(size, size)
    return image * np.pi / len(angles)


class NativeBackprojector:
    def __init__(self, path: Path | None = None):
        path = path or ROOT / "build/libbackproject.so"
        if not path.exists():
            raise FileNotFoundError(f"Run 'make' first; missing {path}")
        self.lib = ctypes.CDLL(str(path))
        pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        common = [pointer, pointer, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                  ctypes.c_double, ctypes.c_double, pointer]
        self.lib.bp_serial.argtypes = common
        self.lib.bp_serial.restype = ctypes.c_double
        self.lib.bp_openmp.argtypes = common + [ctypes.c_int]
        self.lib.bp_openmp.restype = ctypes.c_double
        self.lib.bp_max_threads.argtypes = []
        self.lib.bp_max_threads.restype = ctypes.c_int

    def backproject(self, filtered: np.ndarray, angles: np.ndarray, size: int,
                    dx: float, ds: float, threads: int = 1,
                    serial: bool = False) -> tuple[np.ndarray, float]:
        if (not isinstance(size,(int,np.integer)) or not 8 <= size <= 16384
                or not isinstance(threads,(int,np.integer)) or not 1 <= threads <= np.iinfo(np.int32).max
                or not np.isfinite([dx,ds]).all() or dx <= 0 or ds <= 0):
            raise ValueError("Invalid image size, spacing, or thread count")
        if np.iscomplexobj(filtered) or np.iscomplexobj(angles):
            raise ValueError("Native inputs must be real")
        filtered = np.ascontiguousarray(filtered, dtype=np.float64)
        angles = np.ascontiguousarray(angles, dtype=np.float64)
        if filtered.ndim != 2 or angles.ndim != 1 or filtered.shape[0] != len(angles):
            raise ValueError("Sinogram and angle dimensions disagree")
        if filtered.shape[1] < 2 or len(angles) < 2:
            raise ValueError("At least two detectors and angles are required")
        if not np.all(np.isfinite(filtered)) or not np.all(np.isfinite(angles)):
            raise ValueError("Non-finite inputs are unsupported")
        out = np.empty((size, size), dtype=np.float64)
        args = [filtered, angles, filtered.shape[1], len(angles), size, dx, ds, out]
        duration = (self.lib.bp_serial(*args) if serial
                    else self.lib.bp_openmp(*args, threads))
        if duration < 0:
            raise RuntimeError("Native backprojection rejected the inputs")
        return out, duration


def reconstruct(data: dict, backend: str = "numpy", threads: int = 1,
                native: NativeBackprojector | None = None) -> tuple[np.ndarray, dict]:
    start = perf_counter()
    validate_dataset(data)
    filtered = ramp_filter(data["sinogram"], float(data["detector_spacing"]))
    filter_seconds = perf_counter() - start
    bp_start = perf_counter()
    args = (filtered, data["angles"], data["image"].shape[0],
            float(data["pixel_spacing"]), float(data["detector_spacing"]))
    if backend == "numpy":
        out = numpy_backproject(*args)
        bp_compute_seconds = perf_counter() - bp_start
    elif backend in {"serial_cpp", "openmp"}:
        if native is None:
            raise ValueError("Provide a preloaded NativeBackprojector")
        out, bp_compute_seconds = native.backproject(*args, threads=threads,
                                                     serial=backend == "serial_cpp")
    else:
        raise ValueError(f"Unsupported backend: {backend}")
    bp_wall_seconds = perf_counter() - bp_start
    return out, {"filter_seconds": filter_seconds,
                 "backprojection_compute_seconds": bp_compute_seconds,
                 "backprojection_wall_seconds": bp_wall_seconds,
                 "reconstruction_wall_seconds": perf_counter() - start}


def quality(reference: np.ndarray, reconstruction: np.ndarray) -> dict:
    difference = reconstruction - reference
    rmse = float(np.sqrt(np.mean(difference**2)))
    dynamic = float(reference.max() - reference.min())
    return {"rmse": rmse, "psnr_db": float(20*np.log10(dynamic/rmse)) if rmse > 0 else None,
            "max_absolute_error": float(np.max(np.abs(difference)))}
