"""Optional process-level reconstruction using row decomposition and MPI Gatherv."""
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from time import perf_counter
import numpy as np
from ct_reference import ROOT,validate_dataset
from ct_pipeline import ramp_filter


def available():
    return bool(shutil.which("mpiexec") and (ROOT/"build/ct_mpi").is_file())


def reconstruct_mpi(data,precision="fp32",ranks=2):
    start=perf_counter()
    validate_dataset(data)
    if precision not in ("fp32","fp64") or not isinstance(ranks,int) or ranks<1:
        raise ValueError("Choose fp32/fp64 and a positive integer process count")
    if not available():
        raise RuntimeError("MPI is optional: install Open MPI and run make mpi")
    dtype=np.dtype("float32" if precision=="fp32" else "float64")
    n=data["image"].shape[0];m,d=data["sinogram"].shape
    filter_start=perf_counter()
    filtered=ramp_filter(data["sinogram"],float(data["detector_spacing"]),dtype)
    filter_seconds=perf_counter()-filter_start
    with tempfile.TemporaryDirectory(prefix="parallel-ct-mpi-") as folder:
        source,target=Path(folder)/"input.bin",Path(folder)/"output.bin"
        with source.open("wb") as stream:
            stream.write(struct.pack("<5Q2d",0x4354464250303031,n,m,d,int(dtype==np.float32),
                float(data["pixel_spacing"]),float(data["detector_spacing"])))
            stream.write(np.asarray(data["angles"],dtype="<f8").tobytes())
            stream.write(filtered.astype(dtype.newbyteorder("<"),copy=False).tobytes())
        command=[shutil.which("mpiexec")]
        if hasattr(os,"geteuid") and os.geteuid()==0:command.append("--allow-run-as-root")
        command += ["--bind-to","none","-n",str(ranks),str(ROOT/"build/ct_mpi"),str(source),str(target)]
        launch=perf_counter()
        environment=os.environ.copy()
        environment.setdefault("UCX_VFS_ENABLE","n")
        process=subprocess.run(command,capture_output=True,text=True,timeout=180,env=environment)
        launch_seconds=perf_counter()-launch
        if process.returncode:
            raise RuntimeError("MPI reconstruction failed: "+process.stderr[-2000:])
        image=np.fromfile(target,dtype=dtype.newbyteorder("<"))
        if image.size!=n*n or not np.isfinite(image).all():
            raise RuntimeError("MPI output has invalid dimensions or values")
        metrics=json.loads(Path(str(target)+".json").read_text())
    metrics.update(filter_seconds=filter_seconds,launch_seconds=launch_seconds,
        helper_wall_seconds=perf_counter()-start,image_dtype=str(dtype),
        native_timing_scope="broadcast + local backprojection + gather; file I/O and process startup excluded",
        helper_timing_scope="filter + temporary file I/O + launcher + output read")
    return image.reshape(n,n),metrics
