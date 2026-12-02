"""Complete FP64/FP32 filtered backprojection and sampled tile refinement."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import fft

from ct_reference import ROOT, validate_dataset

MODES = ("fp64", "fp32", "kahan32", "mixed", "sampled", "auto")


def ramp_filter(sinogram, spacing, dtype=np.float64):
    """Preserve FP32 through the real FFT, ramp multiplication and inverse FFT."""
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("The filter supports only float32 and float64")
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Detector spacing must be finite and positive")
    data = np.ascontiguousarray(sinogram, dtype=dtype)
    if data.ndim != 2 or min(data.shape) < 2 or not np.isfinite(data).all():
        raise ValueError("Expected finite [angle, detector] projection data")
    length = 1 << (2*data.shape[1]-1).bit_length()
    frequency = np.arange(length//2+1, dtype=dtype)*dtype.type(1.0/(length*spacing))
    spectrum = fft.rfft(data, n=length, axis=1, workers=1)
    spectrum *= frequency[None, :]
    out = fft.irfft(spectrum, n=length, axis=1, workers=1)[:, :data.shape[1]]
    if out.dtype != dtype:
        raise RuntimeError("FFT unexpectedly changed precision")
    return np.ascontiguousarray(out)


def tile_pixels(mask, size, tile):
    return np.repeat(np.repeat(mask, tile, axis=0), tile, axis=1)[:size, :size]


class Engine:
    def __init__(self, path=None):
        path = Path(path or ROOT/"build/libct_engine.so")
        if not path.is_file():
            raise FileNotFoundError("Build the native library first with make")
        self.lib = ctypes.CDLL(str(path))
        pointer, integer, real = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        self.lib.ct_backproject.argtypes = [pointer,pointer,integer,integer,integer,
            real,real,integer,integer,integer,pointer,pointer,pointer]
        self.lib.ct_probe.argtypes = [pointer,pointer,pointer,integer,integer,integer,
            real,real,integer,integer,pointer,pointer,pointer]
        self.lib.ct_refine.argtypes = [pointer,pointer,integer,integer,integer,real,
            real,integer,pointer,integer,integer,pointer,pointer,pointer]
        for name in ("ct_backproject", "ct_probe", "ct_refine"):
            getattr(self.lib,name).restype = ctypes.c_int

    @staticmethod
    def pointers(*arrays):
        return [ctypes.c_void_p(a.ctypes.data) for a in arrays]

    @staticmethod
    def inputs(filtered, angles, size, dx, ds, threads):
        if not isinstance(size,(int,np.integer)) or size < 8 or size > 16384:
            raise ValueError("Image width must be an integer between 8 and 16384")
        if not isinstance(threads,(int,np.integer)) or not 0 <= threads <= np.iinfo(np.int32).max:
            raise ValueError("Thread count must be a nonnegative integer; 0 selects serial")
        if not np.isfinite([dx,ds]).all() or dx <= 0 or ds <= 0:
            raise ValueError("Spacing must be finite and positive")
        if np.iscomplexobj(filtered) or np.iscomplexobj(angles):
            raise ValueError("Native inputs must be real")
        data = np.ascontiguousarray(filtered)
        theta = np.ascontiguousarray(angles,dtype=np.float64)
        if data.dtype not in (np.dtype("float32"),np.dtype("float64")):
            raise ValueError("Native input must use float32 or float64")
        if data.ndim != 2 or theta.ndim != 1 or data.shape[0] != theta.size or min(data.shape) < 2:
            raise ValueError("Projection and angle dimensions disagree")
        if not np.isfinite(data).all() or not np.isfinite(theta).all():
            raise ValueError("Native inputs must be finite")
        if max(data.shape) > 1_000_000 or size*size > np.iinfo(np.int32).max:
            raise ValueError("Input exceeds the supported indexing range")
        return data,theta

    def backproject(self, filtered, angles, size, dx, ds, threads=1, accumulation="plain"):
        start = perf_counter()
        data,theta = self.inputs(filtered,angles,size,dx,ds,threads)
        if accumulation not in ("plain","kahan","fp64"):
            raise ValueError("Unknown accumulation method")
        precision = int(data.dtype==np.float32)
        output_dtype = np.float64 if accumulation=="fp64" else data.dtype
        out = np.empty((size,size),dtype=output_dtype)
        timing = np.empty(3,dtype=np.float64)
        team = np.empty(1,dtype=np.int32)
        p,q,o,t,g = self.pointers(data,theta,out,timing,team)
        status = self.lib.ct_backproject(p,q,data.shape[1],data.shape[0],size,dx,ds,
            precision,{"plain":0,"kahan":1,"fp64":2}[accumulation],threads,o,t,g)
        if status or not np.isfinite(out).all():
            raise RuntimeError("Native backprojection failed")
        return out,{"setup_seconds":float(timing[0]),"compute_seconds":float(timing[1]),
            "native_seconds":float(timing[2]),"wrapper_seconds":perf_counter()-start,
            "actual_threads":int(team[0])}

    def probe(self, high, low, theta, size, dx, ds, tile=16, threads=1):
        high,theta = self.inputs(high,theta,size,dx,ds,threads)
        if high.dtype != np.float64 or low.dtype != np.float32 or low.shape != high.shape:
            raise ValueError("Probes need matching FP64 and FP32 filtered data")
        if not isinstance(tile,int) or not 1 <= tile <= 16384 or not np.isfinite(low).all():
            raise ValueError("Invalid tile size or FP32 data")
        low = np.ascontiguousarray(low)
        across=(size+tile-1)//tile
        errors=np.empty((across,across),dtype=np.float64)
        timing=np.empty(2,dtype=np.float64); team=np.empty(1,dtype=np.int32)
        p,l,a,e,t,g=self.pointers(high,low,theta,errors,timing,team)
        count=self.lib.ct_probe(p,l,a,high.shape[1],high.shape[0],size,dx,ds,tile,
                               max(1,threads),e,t,g)
        if count<0 or not np.isfinite(errors).all():
            raise RuntimeError("Tile probes failed")
        return errors,{"probe64_seconds":float(timing[0]),"probe32_seconds":float(timing[1]),
                       "probe_count":count,"actual_threads":int(team[0])}

    def refine(self, high, theta, output, ids, dx, ds, tile=16, threads=1):
        if not isinstance(output,np.ndarray) or output.ndim != 2:
            raise ValueError("Refinement output must be a square FP64 array")
        size=output.shape[0]
        high,theta=self.inputs(high,theta,size,dx,ds,threads)
        if high.dtype != np.float64 or output.dtype != np.float64 or output.shape!=(size,size) or not output.flags.c_contiguous:
            raise ValueError("Refinement needs contiguous FP64 inputs and output")
        if not isinstance(tile,int) or not 1 <= tile <= 16384:
            raise ValueError("Tile size must be an integer between 1 and 16384")
        raw_ids=np.asarray(ids)
        across=(size+tile-1)//tile
        if (raw_ids.ndim!=1 or (raw_ids.size and raw_ids.dtype.kind not in "iu")
                or np.any(raw_ids<0) or np.any(raw_ids>=across*across)
                or len(np.unique(raw_ids))!=raw_ids.size):
            raise ValueError("Selected tile IDs must be unique integers in range")
        ids=np.ascontiguousarray(raw_ids,dtype=np.int32)
        timing=np.empty(1,dtype=np.float64);team=np.empty(1,dtype=np.int32)
        p,a,o,i,t,g=self.pointers(high,theta,output,ids,timing,team)
        status=self.lib.ct_refine(p,a,high.shape[1],high.shape[0],size,dx,ds,tile,
                                 i,ids.size,max(1,threads),o,t,g)
        if status:
            raise ValueError("Invalid refinement indices or parameters")
        return float(timing[0])


@lru_cache(maxsize=1)
def default_engine():
    return Engine()


def reconstruct(data, mode="fp32", threads=1, tile=16, tolerance=1e-6, safety=8.0, engine=None):
    engine=engine or default_engine() # Initial library loading is outside steady-state timing.
    start=perf_counter()
    if mode not in MODES:
        raise ValueError(f"Choose one of {MODES}")
    if not np.isfinite([tolerance,safety]).all() or tolerance<0 or safety<1 or not isinstance(tile,int) or not 1 <= tile <= 16384:
        raise ValueError("Use nonnegative tolerance, safety >= 1, and positive tile size")
    validate_dataset(data)
    size=data["image"].shape[0]
    dx,ds=float(data["pixel_spacing"]),float(data["detector_spacing"])
    filter_start=perf_counter()
    adaptive=mode in ("sampled","auto")
    dtype=np.float64 if mode=="fp64" or adaptive else np.float32
    sino=np.ascontiguousarray(data["sinogram"],dtype=dtype)
    filtered=ramp_filter(sino,ds,dtype)
    filter_seconds=perf_counter()-filter_start
    selected=None
    details={"requested_mode":mode,"requested_threads":threads,"tile_size":tile,
        "tolerance":tolerance,"safety":safety,"filter_dtype":str(filtered.dtype),
        "filter_seconds":filter_seconds,"probe_seconds":0.0,"refinement_seconds":0.0,
        "refined_pixel_fraction":0.0,"policy_has_error_guarantee":False}
    if not adaptive:
        accumulation={"kahan32":"kahan","mixed":"fp64"}.get(mode,"plain")
        image,timing=engine.backproject(filtered,data["angles"],size,dx,ds,threads,accumulation)
        details.update(timing,selected_mode=mode)
        principal=sino.nbytes+filtered.nbytes+image.nbytes
    else:
        low=np.ascontiguousarray(filtered,dtype=np.float32)
        probe_start=perf_counter()
        errors,probe=engine.probe(filtered,low,data["angles"],size,dx,ds,tile,max(1,threads))
        selected=np.ones(errors.shape,dtype=bool) if tolerance==0 else errors*safety>tolerance
        pixel_mask=tile_pixels(selected,size,tile)
        fraction=float(pixel_mask.mean())
        details.update(probe)
        details["probe_seconds"]=perf_counter()-probe_start
        details["selected_tile_fraction"]=float(selected.mean())
        details["flagged_pixel_fraction"]=fraction
        details["max_probe_error"]=float(errors.max())
        scale=size*size/probe["probe_count"]
        predicted64=probe["probe64_seconds"]*scale
        predicted32=probe["probe32_seconds"]*scale
        predicted_selective=predicted32+fraction*predicted64
        details.update(predicted_fp64_seconds=predicted64,predicted_selective_seconds=predicted_selective)
        # A 5% margin avoids routing on tiny differences in the calibration timer.
        fallback=mode=="auto" and (tolerance==0 or predicted_selective>=.95*predicted64)
        if fallback:
            image,timing=engine.backproject(filtered,data["angles"],size,dx,ds,threads)
            details.update(timing,selected_mode="fp64_fallback")
        else:
            low_image,timing=engine.backproject(low,data["angles"],size,dx,ds,threads)
            image=low_image.astype(np.float64)
            ids=np.flatnonzero(selected.ravel()).astype(np.int32)
            duration=engine.refine(filtered,data["angles"],image,ids,dx,ds,tile,max(1,threads)) if ids.size else 0.0
            details.update(timing,selected_mode="sampled_refinement",refinement_seconds=duration,
                           refined_pixel_fraction=fraction)
        principal=sino.nbytes+filtered.nbytes+low.nbytes+image.nbytes+errors.nbytes+selected.nbytes
    details.update(image_dtype=str(image.dtype),filtered_bytes=filtered.nbytes,
        image_bytes=image.nbytes,principal_buffer_bytes=principal,
        reconstruction_seconds=perf_counter()-start)
    return image,details,selected


def numerical_error(reference, image):
    if np.iscomplexobj(reference) or np.iscomplexobj(image):
        raise ValueError("Error metrics require real images")
    reference=np.asarray(reference,dtype=np.float64)
    image=np.asarray(image,dtype=np.float64)
    if (reference.shape!=image.shape or not reference.size
            or not np.isfinite(reference).all() or not np.isfinite(image).all()):
        raise ValueError("Error metrics require finite images with identical nonempty shapes")
    error=image-reference
    norm=float(np.linalg.norm(reference))
    return {"max_abs":float(np.max(np.abs(error))),"rmse":float(np.sqrt(np.mean(error**2))),
            "relative_l2":float(np.linalg.norm(error)/norm) if norm else float(np.linalg.norm(error))}
