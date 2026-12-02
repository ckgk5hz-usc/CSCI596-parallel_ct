#!/usr/bin/env python3
"""Reproduce the final CPU precision, thread-scaling and refinement experiments."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime,timezone
import json
import hashlib
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import numpy as np
import scipy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ct_reference import ROOT,load_ellipses,make_dataset,quality
from ct_pipeline import Engine,reconstruct,numerical_error,tile_pixels


def csv_write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def phantom(name,size,views=360):
    if name=="head":ellipses=load_ellipses()
    else:
        seed=int(name.rsplit("_",1)[1]);rng=np.random.default_rng(seed)
        ellipses=[[.15,.85,.90,0,0,0]]
        for _ in range(7):
            ellipses.append([rng.uniform(.08,.6),rng.uniform(.03,.24),rng.uniform(.03,.3),
                rng.uniform(-.4,.4),rng.uniform(-.4,.4),rng.uniform(-80,80)])
        ellipses=np.asarray(ellipses,dtype=np.float64)
    initial=make_dataset(size,views,ellipses)
    ellipses=ellipses.copy();ellipses[:,0]/=np.ptp(initial["image"])
    return make_dataset(size,views,ellipses)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes",type=int,nargs="+",default=[128,256,512])
    p.add_argument("--threads",type=int,nargs="+",default=[0,1,2,4,8])
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--output",type=Path,default=ROOT/"results/final")
    p.add_argument("--quick",action="store_true")
    args=p.parse_args()
    if args.quick:args.sizes=[64,128];args.threads=[0,1,2];args.repeats=3
    if min(args.sizes)<8 or min(args.threads)<0 or args.repeats<3:
        p.error("Use image widths >=8, nonnegative thread counts, and at least 3 repeats")
    if 0 not in args.threads:p.error("Include the serial baseline --threads 0")
    folder=args.output;folder.mkdir(parents=True,exist_ok=True)
    engine=Engine();rng=random.Random(20261129)
    cpu_raw=[];cpu_summary=[];validation=[]
    for size in args.sizes:
        data=phantom("head",size)
        reference,_,_=reconstruct(data,"fp64",0,engine=engine)
        configs=[(mode,t) for mode in ["fp64","fp32","kahan32","mixed"] for t in args.threads]
        warm={}
        for mode,t in configs:
            image,record,_=reconstruct(data,mode,t,engine=engine)
            warm[(mode,t)]=(image,record)
        for mode in ["fp64","fp32","kahan32","mixed"]:
            for t in args.threads:
                np.testing.assert_array_equal(warm[(mode,t)][0],warm[(mode,0)][0])
        for repeat in range(args.repeats):
            order=configs.copy();rng.shuffle(order)
            for mode,t in order:
                image,record,_=reconstruct(data,mode,t,engine=engine)
                np.testing.assert_array_equal(image,warm[(mode,t)][0])
                cpu_raw.append({"size":size,"views":360,"mode":mode,"threads":t,
                    "repeat":repeat,"actual_threads":record["actual_threads"],
                    "total_seconds":record["reconstruction_seconds"],
                    "filter_seconds":record["filter_seconds"],"compute_seconds":record["compute_seconds"],
                    "native_seconds":record["native_seconds"]})
        for mode,t in configs:
            image,record=warm[(mode,t)]
            rows=[r for r in cpu_raw if r["size"]==size and r["mode"]==mode and r["threads"]==t]
            times=[r["total_seconds"] for r in rows]
            base=[r["total_seconds"] for r in cpu_raw if r["size"]==size and r["mode"]==mode and r["threads"]==0]
            fp64=[r["total_seconds"] for r in cpu_raw if r["size"]==size and r["mode"]=="fp64" and r["threads"]==0]
            summary={"size":size,"views":360,"mode":mode,"threads":t,"actual_threads":record["actual_threads"],
                "repeats":args.repeats,"median_ms":float(np.median(times)*1000),
                "q25_ms":float(np.quantile(times,.25)*1000),"q75_ms":float(np.quantile(times,.75)*1000),
                "bp_median_ms":float(np.median([r["compute_seconds"] for r in rows])*1000),
                "filter_median_ms":float(np.median([r["filter_seconds"] for r in rows])*1000),
                "thread_speedup":float(np.median(base)/np.median(times)),
                "speedup_vs_serial_fp64":float(np.median(fp64)/np.median(times)),
                "principal_buffer_bytes":record["principal_buffer_bytes"],"output_dtype":record["image_dtype"],
                "filter_dtype":record["filter_dtype"],**numerical_error(reference,image),
                "phantom_rmse":quality(data["image"],image)["rmse"],"phantom_psnr_db":quality(data["image"],image)["psnr_db"]}
            cpu_summary.append(summary)
        validation.append({"size":size,"ellipse_parameters":data["ellipses"].tolist(),
            "all_thread_counts_bitwise_equal_within_each_mode":True})
        print(f"CPU precision and thread experiment: {size}x{size} complete",flush=True)
        csv_write(folder/"cpu_raw.csv",cpu_raw);csv_write(folder/"cpu_summary.csv",cpu_summary)

    quality_rows=[]
    quality_size=128 if args.quick else 256
    data=phantom("head",quality_size)
    for views in [30,90,180,360]:
        subset=dict(data);indices=np.arange(0,360,360//views)
        subset["angles"]=data["angles"][indices];subset["sinogram"]=data["sinogram"][indices]
        ref,_,_=reconstruct(subset,"fp64",0,engine=engine)
        for mode in ["fp64","fp32"]:
            image,_,_=reconstruct(subset,mode,1,engine=engine)
            quality_rows.append({"size":quality_size,"views":views,"mode":mode,
                **quality(data["image"],image),"numerical_max_abs":numerical_error(ref,image)["max_abs"]})
    csv_write(folder/"quality_vs_views.csv",quality_rows)

    adaptive_raw=[];adaptive_summary=[];baseline_raw=[];baseline_summary=[]
    cases=["head","random_17"] if args.quick else ["head","random_17","random_29","random_41"]
    modes=[("sampled",e) for e in [1e-5,1e-6,1e-7]]+[("auto",e) for e in [1e-5,1e-6,1e-7]]
    worker=min(4,max(args.threads)) or 1
    for case in cases:
        data=phantom(case,quality_size)
        reference,_,_=reconstruct(data,"fp64",worker,engine=engine)
        # Save enough information to regenerate held-out phantoms exactly.
        validation.append({"case":case,"size":quality_size,"ellipse_parameters":data["ellipses"].tolist()})
        configs=[("fp64",0.0),("fp32",0.0)]+modes
        for mode,tolerance in configs:
            reconstruct(data,mode,worker,tolerance=tolerance,engine=engine)
        for repeat in range(args.repeats):
            order=configs.copy();rng.shuffle(order)
            for order_index,(mode,tolerance) in enumerate(order):
                image,record,mask=reconstruct(data,mode,worker,tolerance=tolerance,engine=engine)
                error=numerical_error(reference,image)
                if mode in ("fp64","fp32"):
                    baseline_raw.append({"case":case,"size":quality_size,"mode":mode,
                        "repeat":repeat,"order_index":order_index,
                        "actual_threads":record["actual_threads"],
                        "total_seconds":record["reconstruction_seconds"],"max_abs":error["max_abs"]})
                    continue
                violations=int(np.sum(np.abs(image-reference)>tolerance))
                item={"case":case,"size":quality_size,"mode":mode,"tolerance":tolerance,
                    "repeat":repeat,"order_index":order_index,
                    "selected_mode":record["selected_mode"],"actual_threads":record["actual_threads"],
                    "total_seconds":record["reconstruction_seconds"],"probe_seconds":record["probe_seconds"],
                    "refinement_seconds":record["refinement_seconds"],
                    "refined_fraction":record["refined_pixel_fraction"],"flagged_fraction":record["flagged_pixel_fraction"],
                    "max_abs":error["max_abs"],"violating_pixels":violations}
                adaptive_raw.append(item)
        medians={}
        for mode in ("fp64","fp32"):
            runs=[r for r in baseline_raw if r["case"]==case and r["mode"]==mode]
            times=[r["total_seconds"] for r in runs]
            medians[mode]=float(np.median(times)*1000)
            baseline_summary.append({"case":case,"size":quality_size,"mode":mode,
                "actual_threads":runs[0]["actual_threads"],"repeats":args.repeats,
                "median_ms":medians[mode],"q25_ms":float(np.quantile(times,.25)*1000),
                "q75_ms":float(np.quantile(times,.75)*1000),
                "max_abs_worst_run":max(r["max_abs"] for r in runs)})
        for mode,tolerance in modes:
            runs=[r for r in adaptive_raw if r["case"]==case and r["mode"]==mode and r["tolerance"]==tolerance]
            median_ms=float(np.median([r["total_seconds"] for r in runs])*1000)
            adaptive_summary.append({"case":case,"size":quality_size,"mode":mode,"tolerance":tolerance,
                "repeats":args.repeats,"median_ms":median_ms,
                "q25_ms":float(np.quantile([r["total_seconds"] for r in runs],.25)*1000),
                "q75_ms":float(np.quantile([r["total_seconds"] for r in runs],.75)*1000),
                "max_abs_worst_run":max(r["max_abs"] for r in runs),
                "violating_pixels_worst_run":max(r["violating_pixels"] for r in runs),
                "refined_fraction_median":float(np.median([r["refined_fraction"] for r in runs])),
                "fp64_fallback_runs":sum(r["selected_mode"]=="fp64_fallback" for r in runs),
                "speedup_vs_uniform_fp64":medians["fp64"]/median_ms,
                "speedup_vs_uniform_fp32":medians["fp32"]/median_ms})
        print(f"Sampled refinement and cost gate: {case} complete",flush=True)
        csv_write(folder/"adaptive_raw.csv",adaptive_raw);csv_write(folder/"adaptive_summary.csv",adaptive_summary)
        csv_write(folder/"policy_baseline_raw.csv",baseline_raw)
        csv_write(folder/"policy_baseline_summary.csv",baseline_summary)
    environment={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"python":platform.python_version(),
        "numpy":np.__version__,"scipy":scipy.__version__,"platform":platform.platform(),
        "cpu":next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),'unknown') if Path('/proc/cpuinfo').exists() else platform.processor(),
        "compiler":subprocess.run(['g++','--version'],capture_output=True,text=True).stdout.splitlines()[0],
        "logical_cpus_visible":os.cpu_count(),"affinity":sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
        "shared_host":True,"allocated_exclusive_cores":None,
        "timing_scope":"warm in-memory FBP including validation, conversion, filtering, allocation, backprojection and policy; disk I/O/JIT/imports excluded",
        "primary_buffers_scope":"working sinogram + filtered projections + output; excludes FFT workspace, native scratch, Python metadata, and the retained FP64 source dataset/ground truth",
        "master_input_precision":"FP64 master shared across comparisons; the full FP32 path quantizes it before filtering",
        "source_sha256":{name:hashlib.sha256((ROOT/'src'/name).read_bytes()).hexdigest() for name in ['ct_engine.cpp','bp_kernel.hpp','ct_pipeline.py','ct_reference.py']},
        "repository_source_sha256":{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['Makefile','scripts/run_experiments.py']},
        "omp_environment":{k:os.environ.get(k) for k in ['OMP_DYNAMIC','OMP_PROC_BIND','OMP_PLACES']},
        "settings":{"sizes":args.sizes,"threads":args.threads,"repeats":args.repeats,"seed":20261129},
        "validation":validation,"cpu_runs":len(cpu_raw),"adaptive_runs":len(adaptive_raw),
        "policy_baseline_runs":len(baseline_raw),
        "policy_timing_design":"Uniform FP64/FP32 and all policy/tolerance settings shuffled together within each phantom/repetition; same image size and thread request",
        "policy_is_certified":False}
    (folder/"environment.json").write_text(json.dumps(environment,indent=2)+"\n")
    print(f"Saved {len(cpu_raw)} CPU, {len(adaptive_raw)} policy and {len(baseline_raw)} matched baseline measured runs in {folder}",flush=True)


if __name__=="__main__":main()
