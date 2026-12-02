"""Wrapper for the CPU selective-precision feasibility experiment.

The indicator is heuristic, not a rigorous error bound. Filtering remains
float64 for every mode; the experiment isolates backprojection precision.
"""
from __future__ import annotations

import ctypes
from time import perf_counter

import numpy as np

from ct_reference import ROOT


class PrecisionBackprojector:
    MODES = {"fp64": 0, "fp32": 1, "selective": 2}

    def __init__(self):
        self.lib = ctypes.CDLL(str(ROOT / "build/libprecision.so"))
        doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        byte = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
        integer = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        self.lib.bp_precision.argtypes = [doubles, doubles, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_double, doubles, doubles, byte, doubles, integer]
        self.lib.bp_precision.restype = ctypes.c_int

    def backproject(self, filtered, angles, size, dx, ds, mode="fp64",
                    tile=16, threads=1, tolerance=1e-4):
        start = perf_counter()
        if mode not in self.MODES or size < 8 or tile < 1 or threads < 1:
            raise ValueError("Invalid mode, size, tile size, or thread count")
        if not all(np.isfinite(v) for v in (dx, ds, tolerance)) or min(dx, ds) <= 0 or tolerance < 0:
            raise ValueError("Use finite positive spacing and a nonnegative tolerance")
        if np.iscomplexobj(filtered) or np.iscomplexobj(angles):
            raise ValueError("Native inputs must be real")
        filtered = np.ascontiguousarray(filtered, dtype=np.float64)
        angles = np.ascontiguousarray(angles, dtype=np.float64)
        if filtered.ndim != 2 or angles.ndim != 1 or filtered.shape[0] != len(angles):
            raise ValueError("Inconsistent projection and angle shapes")
        if min(filtered.shape) < 2 or not np.all(np.isfinite(filtered)) or not np.all(np.isfinite(angles)):
            raise ValueError("Expected finite input with at least two angles and detectors")
        if np.max(np.abs(filtered)) > np.finfo(np.float32).max / max(16, len(angles)):
            raise ValueError("Input scale is unsafe for this FP32 prototype")
        out = np.empty((size, size), dtype=np.float64)
        indicator = np.zeros((size, size), dtype=np.float64)
        across = (size+tile-1)//tile
        mask = np.zeros((across, across), dtype=np.uint8)
        timings = np.empty(5, dtype=np.float64)
        team = np.empty(1, dtype=np.int32)
        count = self.lib.bp_precision(filtered, angles, filtered.shape[1], len(angles),
            size, dx, ds, self.MODES[mode], tile, threads, tolerance, out, indicator,
            mask, timings, team)
        if count < 0 or not np.all(np.isfinite(out)) or not np.all(np.isfinite(indicator)):
            raise RuntimeError("Native precision prototype failed")
        names = ["setup_seconds", "first_pass_seconds", "selection_seconds",
                 "refinement_seconds", "native_seconds"]
        record = dict(zip(names, (float(v) for v in timings), strict=True))
        record.update(wall_seconds=perf_counter()-start, actual_threads=int(team[0]),
                      refined_tiles=count, total_tiles=mask.size)
        return out, indicator, mask.astype(bool), record


def expand_tiles(mask, size, tile):
    """Convert a tile decision grid into its exact covered pixel mask."""
    return np.repeat(np.repeat(mask, tile, axis=0), tile, axis=1)[:size, :size]
