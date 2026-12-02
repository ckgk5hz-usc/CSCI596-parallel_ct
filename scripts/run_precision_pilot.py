#!/usr/bin/env python3
"""Measure CPU selective-precision feasibility; no GPU or novelty claim."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ct_reference import ROOT, load_ellipses, make_dataset, ramp_filter
from precision_reference import PrecisionBackprojector, expand_tiles


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--views", type=int, default=360)
    parser.add_argument("--tile", type=int, default=16)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--tolerances", type=float, nargs="+", default=[1e-3, 1e-4, 1e-5, 1e-6])
    args = parser.parse_args()
    if (min(args.sizes) < 8 or args.views < 2 or args.tile < 1 or args.threads < 1
            or args.repeats < 3 or any(not np.isfinite(t) or t <= 0 for t in args.tolerances)):
        parser.error("Use valid sizes/views, positive tile/threads/tolerances, and >=3 repeats")
    engine = PrecisionBackprojector()
    rng = random.Random(59618)
    cases = {"ellipse_head": load_ellipses(), "thin_ellipses": np.array([
        [0.5, .85, .90, 0, 0, 0], [-.2, .70, .75, 0, 0, 0],
        [2, .020, .45, -.35, -.15, 27], [1.3, .015, .32, .35, .20, -32],
        [.5, .10, .02, 0, -.45, 15]], dtype=np.float64)}
    configs = [("fp64", None), ("fp32", None)] + [("selective", t) for t in args.tolerances]
    summaries, raw, datasets = [], [], []
    preview = None
    for name, ellipses in cases.items():
        for size in args.sizes:
            data = make_dataset(size, args.views, ellipses)
            # Normalize the synthetic attenuation range to make absolute
            # numerical tolerances comparable across these two phantom types.
            scale = float(np.ptp(data["image"]))
            normalized = ellipses.copy()
            normalized[:, 0] /= scale
            data = make_dataset(size, args.views, normalized)
            start = perf_counter()
            filtered = ramp_filter(data["sinogram"], float(data["detector_spacing"]))
            filter_time = perf_counter()-start
            dx, ds = float(data["pixel_spacing"]), float(data["detector_spacing"])
            def run(mode, tolerance):
                return engine.backproject(filtered, data["angles"], size, dx, ds, mode,
                    tile=args.tile, threads=args.threads, tolerance=tolerance or 0.0)
            high, *_ = run("fp64", None)
            low, *_ = run("fp32", None)
            low_error = np.abs(low-high)
            measured, outputs = [], {}
            for config in configs:
                outputs[config] = run(*config)  # warm each configuration
            for repeat in range(args.repeats):
                order = configs.copy()
                rng.shuffle(order)
                for mode, tolerance in order:
                    out, indicator, mask, timing = run(mode, tolerance)
                    previous = outputs[(mode, tolerance)][0]
                    np.testing.assert_array_equal(out, previous)
                    row = {"case":name, "size":size, "views":args.views,
                           "mode":mode, "tolerance":tolerance, "repeat":repeat,
                           "requested_threads":args.threads, **timing}
                    raw.append(row)
                    measured.append(row)
            base_time = float(np.median([r["wall_seconds"] for r in measured if r["mode"]=="fp64"]))
            for mode, tolerance in configs:
                out, indicator, mask, timing = outputs[(mode, tolerance)]
                selected = expand_tiles(mask, size, args.tile)
                error = np.abs(out-high)
                subset = [r for r in measured if r["mode"]==mode and r["tolerance"]==tolerance]
                times = [r["wall_seconds"] for r in subset]
                summary = {"case":name, "size":size, "views":args.views,
                    "mode":mode, "tolerance":tolerance, "tile_size":args.tile,
                    "repeats":args.repeats, "actual_threads":timing["actual_threads"],
                    "wall_median_ms":float(np.median(times)*1000),
                    "wall_q25_ms":float(np.quantile(times,.25)*1000),
                    "wall_q75_ms":float(np.quantile(times,.75)*1000),
                    "speedup_vs_fp64":base_time/float(np.median(times)),
                    "max_abs_vs_fp64":float(error.max()),
                    "rmse_vs_fp64":float(np.sqrt(np.mean(error**2))),
                    "refined_tile_fraction":float(mask.mean()),
                    "refined_pixel_fraction":float(selected.mean()),
                    "violating_pixels":int(np.sum(error>tolerance)) if tolerance else None,
                    "unselected_fp32_violations":int(np.sum((low_error>tolerance)&~selected)) if tolerance else None,
                    "indicator_underestimated_pixels":int(np.sum(low_error>indicator)) if mode=="selective" else None}
                for key in ["setup_seconds","first_pass_seconds","selection_seconds","refinement_seconds"]:
                    summary[key.replace("_seconds","_median_ms")] = float(np.median([r[key] for r in subset])*1000)
                summaries.append(summary)
            datasets.append({"case":name,"size":size,"views":args.views,
                "normalized_ellipses":normalized.tolist(),"data_range":float(np.ptp(data["image"])),
                "filter_seconds_single_run":filter_time})
            print(f"{name} {size}x{size}: FP32 max error={low_error.max():.3e}",flush=True)
            if name=="ellipse_head" and size==max(args.sizes):
                chosen=min(args.tolerances,key=lambda t:abs(np.log10(t)+4))
                out, indicator, mask, _=outputs[("selective",chosen)]
                preview={"size":size,"truth":high,"fp32_error":low_error,
                    "indicator":indicator,"mask":expand_tiles(mask,size,args.tile),
                    "tolerance":chosen}
    result = {"stage":"CPU proof of concept for a proposed selective-precision extension",
        "timestamp_utc":datetime.now(timezone.utc).isoformat(),
        "python":platform.python_version(),"numpy":np.__version__,
        "compiler":subprocess.run(["g++","--version"],capture_output=True,text=True,check=True).stdout.splitlines()[0],
        "compile_flags":"Makefile CXXFLAGS plus -ffp-contract=off -fopenmp",
        "scope":"Shared CPU host; wrapper and native backprojection including setup/indicator/refinement; filter and disk I/O excluded",
        "indicator_status":"Heuristic. Constant 12 and local slope window are not a proved bound or a calibrated statistical model.",
        "estimator_uses_fp64_reference":False,"correctness_evaluation_uses_fp64_reference":True,
        "gpu_implemented":False,"global_novelty_verified":False,
        "settings":vars(args),"datasets":datasets,"summary":summaries,
        "raw_run_count":len(raw)}
    directory=ROOT/"results"
    directory.mkdir(exist_ok=True)
    (directory/"precision_pilot.json").write_text(json.dumps(result,indent=2)+"\n")
    write_csv(directory/"precision_summary.csv",summaries)
    write_csv(directory/"precision_timings_raw.csv",raw)
    plot(preview,summaries,directory/"figures/precision_pilot.png")
    print(f"Saved {len(raw)} measured runs and {len(summaries)} summaries.",flush=True)


def plot(preview, summaries, path):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,3,figsize=(12.5,8),constrained_layout=True)
    axes[0,0].imshow(preview["truth"],cmap="gray",vmin=0,vmax=1)
    axes[0,0].set_title("FP64 reference reconstruction")
    for ax,key,title in [(axes[0,1],"fp32_error","FP32 error versus FP64"),
                         (axes[0,2],"indicator","Heuristic error indicator")]:
        im=ax.imshow(np.log10(np.maximum(preview[key],1e-12)),cmap="magma",vmin=-9,vmax=-3)
        ax.set_title(title)
        fig.colorbar(im,ax=ax,shrink=.8,label="log10 absolute value")
    axes[1,0].imshow(preview["mask"],cmap="gray",vmin=0,vmax=1)
    axes[1,0].set_title(f"Tiles recomputed at tolerance {preview['tolerance']:.0e}\nwhite = recomputed in FP64")
    for ax in [*axes[0,:],axes[1,0]]:
        ax.axis("off")
    selected=[s for s in summaries if s["case"]=="ellipse_head" and s["size"]==preview["size"] and s["mode"]=="selective"]
    selected.sort(key=lambda s:s["tolerance"])
    axes[1,1].semilogx([s["tolerance"] for s in selected],[100*s["refined_pixel_fraction"] for s in selected],"o-")
    axes[1,1].set(xlabel="Requested absolute tolerance",ylabel="Pixels recomputed (%)",ylim=(-3,103),title="Conservatism costs work")
    axes[1,1].grid(alpha=.2)
    modes=[s for s in summaries if s["case"]=="ellipse_head" and s["size"]==preview["size"] and (s["mode"]!="selective" or s["tolerance"]==preview["tolerance"])]
    values=[s["wall_median_ms"] for s in modes]
    axes[1,2].bar(["FP64","FP32","Selective"],values,color=["#555555","#4387a5","#b9773d"])
    axes[1,2].set(ylabel="Median backprojection wrapper time (ms)",title="CPU feasibility timing; not GPU")
    for i,v in enumerate(values):
        axes[1,2].text(i,v,f"{v:.1f}",ha="center",va="bottom",fontsize=9)
    axes[1,2].set_ylim(0,max(values)*1.18)
    fig.suptitle("Selective-precision CPU prototype: heuristic indicator, no guaranteed error bound",fontsize=13,fontweight="bold")
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path,dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
