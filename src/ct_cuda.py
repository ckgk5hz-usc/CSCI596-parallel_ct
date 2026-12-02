"""Optional CUDA implementation. Importing this module does not require CuPy."""
from functools import lru_cache
from time import perf_counter
import numpy as np
from ct_reference import ROOT,validate_dataset
from ct_pipeline import MODES


def status():
    try:
        import cupy as cp
        count=cp.cuda.runtime.getDeviceCount()
        if not count:return {"available":False,"reason":"No CUDA device"}
        properties=cp.cuda.runtime.getDeviceProperties(0)
        name=properties["name"]
        if isinstance(name,bytes):name=name.decode()
        return {"available":True,"gpu":name,"cupy":cp.__version__}
    except Exception as error:
        return {"available":False,"reason":f"{type(error).__name__}: {error}"}


class CudaEngine:
    def __init__(self):
        state=status()
        if not state["available"]:raise RuntimeError("CUDA unavailable: "+state["reason"])
        import cupy as cp
        self.cp=cp
        source=(ROOT/"src/ct_cuda.cu").read_text().replace(
            '#include "bp_kernel.hpp"',(ROOT/"src/bp_kernel.hpp").read_text())
        self.module=cp.RawModule(code=source,options=("-std=c++17","--fmad=false"))
        self.kernels={name:self.module.get_function(name) for name in
            ["bp64","bp32","bp_kahan32","bp_mixed","probe64","probe32","refine64"]}
        self.state=state

    def stage(self,function):
        cp=self.cp
        start,stop=cp.cuda.Event(),cp.cuda.Event()
        start.record();value=function();stop.record();stop.synchronize()
        return value,float(cp.cuda.get_elapsed_time(start,stop))/1000


@lru_cache(maxsize=1)
def default_engine():return CudaEngine()


def reconstruct_cuda(data,mode="fp32",tile=16,tolerance=1e-6,safety=8.0,engine=None):
    engine=engine or default_engine() # Context creation and JIT compilation are outside warm timings.
    cp=engine.cp
    start=perf_counter()
    validate_dataset(data)
    if mode not in MODES or not isinstance(tile,int) or not 1 <= tile <= 16384 or not np.isfinite([tolerance,safety]).all() or tolerance<0 or safety<1:
        raise ValueError("Invalid CUDA reconstruction settings")
    n=data["image"].shape[0];m,d=data["sinogram"].shape
    dx,ds=float(data["pixel_spacing"]),float(data["detector_spacing"])
    adaptive=mode in ("sampled","auto")
    dtype=np.dtype("float64" if mode=="fp64" or adaptive else "float32")
    def upload():
        return cp.asarray(data["sinogram"],dtype=dtype),cp.asarray(data["angles"],dtype=dtype)
    (sino,theta),upload_seconds=engine.stage(upload)
    length=1<<(2*d-1).bit_length()
    def filtering():
        frequency=cp.arange(length//2+1,dtype=dtype)*dtype.type(1/(length*ds))
        spectrum=cp.fft.rfft(sino,n=length,axis=1)
        spectrum*=frequency[None,:]
        return cp.ascontiguousarray(cp.fft.irfft(spectrum,n=length,axis=1)[:,:d])
    filtered,filter_seconds=engine.stage(filtering)
    if filtered.dtype!=dtype:raise RuntimeError("CUDA FFT changed precision")
    def geometry():return cp.cos(theta),cp.sin(theta)
    (c,s),geometry_seconds=engine.stage(geometry)
    mask=None;probe_seconds=refine_seconds=0.0
    def launch(array,cosine,sine,name,out):
        scalar=np.float32 if array.dtype==cp.float32 else np.float64
        args=(array,cosine,sine,np.int32(d),np.int32(m),np.int32(n),scalar(dx),scalar(ds),out)
        engine.kernels[name](((n*n+255)//256,),(256,),args)
    if not adaptive:
        output_dtype=np.float64 if mode in ("fp64","mixed") else np.float32
        output=cp.empty((n,n),dtype=output_dtype)
        name={"fp64":"bp64","fp32":"bp32","kahan32":"bp_kahan32","mixed":"bp_mixed"}[mode]
        _,kernel_seconds=engine.stage(lambda:launch(filtered,c,s,name,output))
        selected_mode=mode;refined_fraction=0.0
    else:
        low=filtered.astype(cp.float32)
        angles32=theta.astype(cp.float32)
        cl,sl=cp.cos(angles32),cp.sin(angles32)
        across=(n+tile-1)//tile;count=across*across*9
        high_samples=cp.empty(count,dtype=cp.float64);low_samples=cp.empty(count,dtype=cp.float32)
        def probe(name,array,cosine,sine,out,scalar):
            engine.kernels[name](((count+255)//256,),(256,),
                (array,cosine,sine,np.int32(d),np.int32(m),np.int32(n),scalar(dx),scalar(ds),np.int32(tile),out))
        _,high_time=engine.stage(lambda:probe("probe64",filtered,c,s,high_samples,np.float64))
        _,low_time=engine.stage(lambda:probe("probe32",low,cl,sl,low_samples,np.float32))
        selection_start=perf_counter()
        error=cp.max(cp.abs(high_samples-low_samples.astype(cp.float64)).reshape(-1,9),axis=1)
        selected=cp.ones(error.size,dtype=cp.bool_) if tolerance==0 else error*safety>tolerance
        ids=cp.flatnonzero(selected).astype(cp.int32) # Device-side queue compaction.
        mask=cp.asnumpy(selected).reshape(across,across)
        weights=np.minimum(tile,n-np.arange(across)*tile)
        fraction=float(np.sum(mask*weights[:,None]*weights[None,:])/(n*n))
        selection_seconds=perf_counter()-selection_start
        probe_seconds=high_time+low_time+selection_seconds
        fallback=mode=="auto" and (tolerance==0 or low_time+fraction*high_time>=.95*high_time)
        output=cp.empty((n,n),dtype=cp.float64)
        if fallback:
            _,kernel_seconds=engine.stage(lambda:launch(filtered,c,s,"bp64",output))
            selected_mode="fp64_fallback";refined_fraction=0.0
        else:
            low_image=cp.empty((n,n),dtype=cp.float32)
            _,kernel_seconds=engine.stage(lambda:launch(low,cl,sl,"bp32",low_image))
            output=low_image.astype(cp.float64)
            if ids.size:
                _,refine_seconds=engine.stage(lambda:engine.kernels["refine64"]((ids.size,),(256,),
                    (filtered,c,s,np.int32(d),np.int32(m),np.int32(n),np.float64(dx),np.float64(ds),np.int32(tile),ids,output)))
            selected_mode="sampled_refinement";refined_fraction=fraction
    image,download_seconds=engine.stage(lambda:cp.asnumpy(output))
    if not np.isfinite(image).all():
        raise RuntimeError("CUDA reconstruction produced non-finite output")
    metrics={"backend":"cuda","requested_mode":mode,"selected_mode":selected_mode,
        "image_dtype":str(image.dtype),"filter_dtype":str(filtered.dtype),
        "upload_seconds":upload_seconds,"filter_seconds":filter_seconds,
        "geometry_seconds":geometry_seconds,"kernel_seconds":kernel_seconds,
        "probe_seconds":probe_seconds,"refinement_seconds":refine_seconds,
        "download_seconds":download_seconds,"reconstruction_seconds":perf_counter()-start,
        "refined_pixel_fraction":refined_fraction,"policy_has_error_guarantee":False,
        "timing_scope":"warm transfer-inclusive host wall time; context/JIT excluded",**engine.state}
    return image,metrics,mask
