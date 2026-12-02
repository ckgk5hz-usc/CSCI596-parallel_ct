#!/usr/bin/env python3
"""Measure MPI communication-inclusive native time and launcher/helper time."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import random
import shutil
import subprocess
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ct_reference import ROOT,make_dataset
from ct_pipeline import reconstruct,numerical_error
from ct_mpi import available,reconstruct_mpi
from run_experiments import csv_write


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes",type=int,nargs="+",default=[256,512])
    p.add_argument("--ranks",type=int,nargs="+",default=[1,2,4])
    p.add_argument("--repeats",type=int,default=3)
    args=p.parse_args()
    if min(args.sizes)<8 or min(args.ranks)<1 or args.repeats<1:
        p.error("Use image widths >=8, positive rank counts and positive repeats")
    folder=ROOT/"results/final";folder.mkdir(parents=True,exist_ok=True)
    if not available():
        for name in ['mpi_raw.csv','mpi_summary.csv']:(folder/name).unlink(missing_ok=True)
        (folder/"mpi_status.json").write_text(json.dumps({"status":"not_run","reason":"MPI executable/launcher unavailable"},indent=2)+"\n")
        print('MPI unavailable; recorded not_run')
        return
    (folder/"mpi_status.json").write_text(json.dumps({"status":"running","validated":False,
        "reason":"Benchmark in progress or interrupted; previous tables are not a completed current run"},indent=2)+"\n")
    raw=[];summary=[];rng=random.Random(20261129)
    for size in args.sizes:
        data=make_dataset(size,360)
        expected={precision:reconstruct(data,precision,0)[0] for precision in ["fp64","fp32"]}
        configs=[(precision,ranks) for precision in ["fp64","fp32"] for ranks in args.ranks]
        for precision,ranks in configs:
            warm,_=reconstruct_mpi(data,precision,ranks)
            np.testing.assert_array_equal(warm,expected[precision])
        for repeat in range(args.repeats):
            order=configs.copy();rng.shuffle(order)
            for order_index,(precision,ranks) in enumerate(order):
                image,timing=reconstruct_mpi(data,precision,ranks)
                np.testing.assert_array_equal(image,expected[precision])
                raw.append({"size":size,"precision":precision,"ranks":ranks,"repeat":repeat,
                    "order_index":order_index,
                    "native_seconds":timing["native_total_seconds"],"compute_seconds":timing["compute_max_seconds"],
                    "distribution_seconds":timing["distribution_seconds"],"gather_seconds":timing["gather_seconds"],
                    "launch_seconds":timing["launch_seconds"],"helper_seconds":timing["helper_wall_seconds"],
                    "exactly_matches_serial":True})
        for precision in ["fp64","fp32"]:
            for ranks in args.ranks:
                rows=[r for r in raw if r["size"]==size and r["precision"]==precision and r["ranks"]==ranks]
                summary.append({"size":size,"precision":precision,"ranks":ranks,"repeats":args.repeats,
                    "native_median_ms":float(np.median([r["native_seconds"] for r in rows])*1000),
                    "compute_median_ms":float(np.median([r["compute_seconds"] for r in rows])*1000),
                    "distribution_median_ms":float(np.median([r["distribution_seconds"] for r in rows])*1000),
                    "gather_median_ms":float(np.median([r["gather_seconds"] for r in rows])*1000),
                    "helper_median_ms":float(np.median([r["helper_seconds"] for r in rows])*1000),
                    "exactly_matches_serial":True})
                print(f"MPI {size} {precision}, {ranks} ranks complete",flush=True)
    csv_write(folder/"mpi_raw.csv",raw);csv_write(folder/"mpi_summary.csv",summary)
    (folder/"mpi_status.json").write_text(json.dumps({"status":"measured","runs":len(raw),
        "decomposition":"contiguous rows, replicated projections, MPI_Gatherv", "validated":True,
        "repeats":args.repeats,"order_seed":20261129,
        "timing_design":"Precision/rank configurations shuffled within each image size/repetition",
        "launcher_version":subprocess.run([shutil.which("mpiexec"),"--version"],capture_output=True,text=True).stdout.splitlines()[0],
        "source_sha256":{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ["Makefile","src/ct_mpi.cpp","src/ct_mpi.py","src/openmpi_runtime_api.hpp",
             "src/bp_kernel.hpp","src/ct_pipeline.py","src/ct_reference.py","scripts/benchmark_mpi.py"]}},indent=2)+"\n")


if __name__=="__main__":main()
