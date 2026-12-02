#!/usr/bin/env python3
"""Validate and benchmark CUDA, or record explicitly that no GPU was available."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import random
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ct_reference import ROOT,make_dataset
from ct_pipeline import reconstruct,numerical_error
from ct_cuda import status,reconstruct_cuda


def measure(args,state):
    data=make_dataset(args.size,360)
    ref,_,_=reconstruct(data,"fp64",0)
    modes=["fp64","fp32","kahan32","mixed","sampled","auto"]
    limits={mode:1e-9 if mode=="fp64" else 1e-3 for mode in modes}
    warm_errors={};runs={mode:[] for mode in modes}
    for mode in modes:
        warm,_,_=reconstruct_cuda(data,mode)
        warm_errors[mode]=numerical_error(ref,warm)
        if warm_errors[mode]["max_abs"]>limits[mode]:
            raise RuntimeError(f"CUDA {mode} validation failed: {warm_errors[mode]}")
    rng=random.Random(20261129)
    for repeat in range(args.repeats):
        order=modes.copy();rng.shuffle(order)
        for order_index,mode in enumerate(order):
            image,timing,_=reconstruct_cuda(data,mode)
            error=numerical_error(ref,image)
            if error["max_abs"]>limits[mode]:
                raise RuntimeError(f"CUDA {mode} repeated-run validation failed: {error}")
            runs[mode].append({"repeat":repeat,"order_index":order_index,
                "numerical_max_abs":error["max_abs"],
                "pixels_above_policy_tolerance":int(np.sum(np.abs(image-ref)>1e-6)) if mode in ("sampled","auto") else None,
                **timing})
    rows=[{"mode":mode,"numerical_vs_cpu_fp64":warm_errors[mode],"runs":runs[mode],
        "median_total_ms":float(np.median([r["reconstruction_seconds"] for r in runs[mode]])*1000)} for mode in modes]
    return {"status":"measured","kernel_compiled":True,"hardware_validated":True,**state,
        "size":args.size,"views":360,"repeats":args.repeats,"results":rows,
        "basic_device_agreement_absolute_limits":limits,"policy_tolerance":1e-6,
        "all_repetitions_checked":True,"order_seed":20261129}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size",type=int,default=256)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--require",action="store_true")
    args=p.parse_args()
    if not 8<=args.size<=16384 or args.repeats<1:
        p.error("Use an image width between 8 and 16384 and positive repeats")
    folder=ROOT/"results/final";folder.mkdir(parents=True,exist_ok=True)
    state=status()
    sources={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
        ['src/ct_cuda.cu','src/ct_cuda.py','src/bp_kernel.hpp','src/ct_pipeline.py',
         'src/ct_reference.py','scripts/benchmark_cuda.py']}
    if not state["available"]:
        result={"status":"not_run","kernel_compiled":False,"hardware_validated":False,
            "source_sha256":sources,**state}
        (folder/"cuda_status.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result,indent=2))
        return 77 if args.require else 0
    pending={"status":"running","kernel_compiled":None,"hardware_validated":False,
        "source_sha256":sources,**state}
    (folder/"cuda_status.json").write_text(json.dumps(pending,indent=2)+"\n")
    try:
        result={**measure(args,state),"source_sha256":sources}
    except Exception as error:
        pending.update(status='failed',reason=f'{type(error).__name__}: {error}')
        (folder/"cuda_status.json").write_text(json.dumps(pending,indent=2)+"\n")
        raise
    (folder/"cuda_status.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    return 0


if __name__=="__main__":sys.exit(main())
