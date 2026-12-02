#!/usr/bin/env python3
"""Generate data, verify reconstructions, and measure a CPU feasibility pilot.

Run from the repository root after `make`. Full external datasets are not
downloaded. Timings are local pilot measurements, not final cluster results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ct_reference import (ROOT, NativeBackprojector, make_dataset, quality,
                          reconstruct, validate_dataset)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[128, 256, 512])
    parser.add_argument("--views", type=int, default=360)
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 3 or min(args.threads) < 1 or min(args.sizes) < 8:
        parser.error("Use at least 3 repetitions, positive threads, and image sizes >= 8")
    if args.views != 360:
        parser.error("This pilot uses 360 views so its sparse-view subsets are nested")
    results = ROOT / "results"
    generated = ROOT / "data/generated"
    figures = results / "figures"
    for directory in [results, generated, figures]:
        directory.mkdir(parents=True, exist_ok=True)
    native = NativeBackprojector()
    generator = random.Random(596)
    audit, numerical, raw_rows, summaries = [], [], [], []
    backends = [("serial_cpp", 1)] + [("openmp", n) for n in args.threads]
    for size in args.sizes:
        print(f"Generating {size} x {size}, {args.views} views", flush=True)
        data = make_dataset(size, args.views)
        path = generated / f"ellipse_head_{size}_{args.views}.npz"
        np.savez_compressed(path, **data)
        # Validate the actual bytes that will be distributed, not only arrays
        # still in memory before serialization.
        with np.load(path, allow_pickle=False) as archive:
            data = {name: archive[name] for name in archive.files}
        entry = validate_dataset(data)
        entry.update({"path": str(path.relative_to(ROOT)),
                      "size_bytes": path.stat().st_size,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "source": "generated locally from data/config/ellipse_head.json",
                      "contains_patient_data": False})
        audit.append(entry)
        numpy_image, _ = reconstruct(data)
        serial_image, _ = reconstruct(data, "serial_cpp", native=native)
        agreement = float(np.max(np.abs(numpy_image-serial_image)))
        if agreement > 1e-10:
            raise RuntimeError(f"Reference agreement failed: {agreement}")
        item = {"size": size, "views": args.views,
                "cpp_vs_numpy_max_abs": agreement,
                **quality(data["image"], serial_image)}
        numerical.append(item)
        for backend, threads in backends:
            warm, _ = reconstruct(data, backend, threads, native)
            if np.max(np.abs(warm - serial_image)) > 1e-12:
                raise RuntimeError("Parallel arithmetic differs from serial")
        size_rows = []
        for repeat in range(args.repeats):
            order = backends.copy()
            generator.shuffle(order)
            for backend, threads in order:
                output, timing = reconstruct(data, backend, threads, native)
                if not np.all(np.isfinite(output)):
                    raise RuntimeError("Non-finite reconstruction")
                row = {"size": size, "views": args.views,
                       "backend": backend, "threads": threads,
                       "repeat": repeat, **timing}
                size_rows.append(row)
                raw_rows.append(row)
        serial_bp = np.median([r["backprojection_compute_seconds"] for r in size_rows
                               if r["backend"] == "serial_cpp"])
        serial_total = np.median([r["reconstruction_wall_seconds"] for r in size_rows
                                  if r["backend"] == "serial_cpp"])
        for backend, threads in backends:
            subset = [r for r in size_rows if (r["backend"], r["threads"]) == (backend, threads)]
            bp = np.array([r["backprojection_compute_seconds"] for r in subset])
            total = np.array([r["reconstruction_wall_seconds"] for r in subset])
            summaries.append({"size": size, "views": args.views, "backend": backend,
                              "threads": threads, "repeats": args.repeats,
                              "bp_median_ms": float(np.median(bp)*1000),
                              "bp_q25_ms": float(np.quantile(bp, .25)*1000),
                              "bp_q75_ms": float(np.quantile(bp, .75)*1000),
                              "bp_speedup_vs_serial_cpp": float(serial_bp/np.median(bp)),
                              "fbp_median_ms": float(np.median(total)*1000),
                              "fbp_speedup_vs_serial_cpp": float(serial_total/np.median(total))})
        print(f"  PSNR={item['psnr_db']:.2f} dB; C++/NumPy max error={agreement:.3e}", flush=True)

    preview_data = make_dataset(256, 360)
    views_rows, images = [], {}
    for views in [30, 90, 180, 360]:
        subset = dict(preview_data)
        indices = np.arange(0, 360, 360//views)
        subset["angles"] = subset["angles"][indices]
        subset["sinogram"] = subset["sinogram"][indices]
        validate_dataset(subset)
        image, timing = reconstruct(subset, "serial_cpp", native=native)
        images[views] = image
        views_rows.append({"views": views, **quality(subset["image"], image),
                           "illustrative_single_run_ms": timing["reconstruction_wall_seconds"]*1000})

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 4, figsize=(15, 8), constrained_layout=True)
    panels = [(preview_data["image"], "Synthetic ground truth"),
              (preview_data["sinogram"].T, "Projection data: 360 views"),
              (images[30], "Reconstruction: 30 views"),
              (images[90], "Reconstruction: 90 views"),
              (images[180], "Reconstruction: 180 views"),
              (images[360], "Reconstruction: 360 views")]
    for ax, (image, title) in zip(axes.ravel(), panels):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1 if "Projection" not in title else None,
                  aspect="auto" if "Projection" in title else "equal")
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.axis("off")
    error = axes[1,2].imshow(np.abs(images[360]-preview_data["image"]), cmap="magma", vmin=0, vmax=.3)
    axes[1,2].set_title("Absolute error: 360 views", fontweight="bold", fontsize=11)
    axes[1,2].axis("off")
    fig.colorbar(error, ax=axes[1,2], shrink=.65)
    axes[1,3].plot([r["views"] for r in views_rows], [r["psnr_db"] for r in views_rows], "o-", color="#176b87")
    axes[1,3].set(xlabel="Projection angles", ylabel="PSNR (dB)", title="Quality versus view count")
    axes[1,3].grid(alpha=.2)
    fig.suptitle("Parallel CT: verified synthetic-data feasibility demo", fontsize=18, fontweight="bold")
    fig.savefig(figures/"reconstruction_preview.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for size in args.sizes:
        subset = sorted([r for r in summaries if r["size"] == size and r["backend"] == "openmp"],
                        key=lambda r:r["threads"])
        axes[0].plot([r["threads"] for r in subset], [r["bp_speedup_vs_serial_cpp"] for r in subset], "o-", label=f"{size} x {size}")
        axes[1].plot([r["threads"] for r in subset], [r["fbp_speedup_vs_serial_cpp"] for r in subset], "o-", label=f"{size} x {size}")
    for ax, title in zip(axes, ["Backprojection compute", "Complete in-memory reconstruction"]):
        ax.axhline(1, color="gray", linewidth=1, linestyle="--")
        ax.set(xlabel="OpenMP threads", ylabel="Speedup over serial C++", title=title,
               xticks=sorted(set(args.threads)))
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle("Local CPU pilot - shared host, not final scaling evidence", fontsize=14)
    fig.savefig(figures/"cpu_pilot.png", dpi=160)
    plt.close(fig)

    compiler = subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    environment = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                   "python": platform.python_version(), "numpy": np.__version__,
                   "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
                   "platform": platform.platform(), "compiler": compiler,
                   "cpu_count_visible": os.cpu_count(),
                   "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
                   "nvcc_available": shutil.which("nvcc") is not None,
                   "nvidia_smi_available": shutil.which("nvidia-smi") is not None,
                   "omp_max_threads": native.lib.bp_max_threads(),
                   "timing_scope": "CPU-only feasibility pilot; no disk I/O; shared Python ramp filter; float64 throughout",
                   "omp_environment": {k:os.environ.get(k) for k in ["OMP_NUM_THREADS","OMP_PROC_BIND","OMP_PLACES"]}}
    report = {"environment": environment, "datasets": audit,
              "numerical_validation": numerical, "benchmark_summary": summaries,
              "sparse_view_quality": views_rows,
              "acceptance": {"datasets_readable": all(d["readable"] for d in audit),
                             "numpy_cpp_agreement": all(d["cpp_vs_numpy_max_abs"]<=1e-10 for d in numerical),
                             "gpu_tested": False, "external_dataset_pixels_validated": False}}
    (results/"feasibility.json").write_text(json.dumps(report, indent=2)+"\n")
    (generated/"manifest.json").write_text(json.dumps({"datasets":audit},indent=2)+"\n")
    write_csv(results/"timings_raw.csv", raw_rows)
    write_csv(results/"benchmark_summary.csv", summaries)
    write_csv(results/"sparse_view_quality.csv", views_rows)
    print("Saved results/feasibility.json and reconstruction/benchmark figures", flush=True)


if __name__ == "__main__":
    main()
