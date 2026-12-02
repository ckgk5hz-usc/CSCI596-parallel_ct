# Experiment design and reproduction

This document describes the original FP64 CPU benchmark and its possible
extensions. For the current research-proposal direction and completed
selective-precision pilot, see `RESEARCH_PROPOSAL.md` and `PRECISION_PILOT.md`.
`make test` now runs 13 tests: the eight reconstruction tests described below
and five precision/refinement tests.

## Current algorithm

For each projection, zero-pad to a power of two at least twice the detector
count. Multiply its real FFT by the nonnegative spatial frequency magnitude,
then invert and retain the original detector range. Each output pixel samples
the filtered projections using linear interpolation at
`s = x*cos(theta) + y*sin(theta)`. Sum over angles and multiply by
`pi / number_of_views`.

OpenMP assigns rows of output pixels using static scheduling. Each pixel owns
its accumulator and writes one output value; no reduction or atomic update
across threads is needed. Angles are accumulated in the same order as the
serial version. All current backends use float64. The ramp filter is shared
Python/NumPy code, so this is parallel backprojection inside an FBP pipeline.

## Correctness checks already completed

`make test` runs eight tests:

1. A uniform disk has the expected analytical chord-length projection.
2. Integrated projections conserve the ellipse phantom's total density.
3. A disk's reconstructed central intensity agrees with its known amplitude.
4. An off-center disk reconstructs at the correct location and orientation.
5. Serial C++ and OpenMP agree with the NumPy interpolation reference.
6. Unsupported fan-beam geometry is rejected.
7. Duplicate endpoints and incomplete angle coverage are rejected.
8. NPZ save/load preserves valid arrays.

The pilot additionally reconstructs each of the three saved input sizes in
NumPy, checks C++ agreement to 1e-10 maximum absolute error, and checks warmed
OpenMP configurations against serial C++ to 1e-12. The observed largest
NumPy/C++ difference is about 3.01e-14 at 512 x 512.

## What the timing columns mean

| Field | Included work |
| --- | --- |
| `filter_seconds` | Shared Python/NumPy ramp filter |
| `backprojection_compute_seconds` | Native C++ angle setup and backprojection; for NumPy, its Python reference operation |
| `backprojection_wall_seconds` | Native operation plus wrapper checks and output allocation |
| `reconstruction_wall_seconds` | Filtering and full backprojection call, including wrapper work |

All current timing scopes exclude phantom generation, disk I/O, quality
metrics, plotting, imports, and initial shared-library loading. An unqualified
claim about the complete application would therefore be inaccurate.

## Local pilot protocol and limitations

Image sizes: 128, 256, 512. Views: 360. Backends: serial C++, OpenMP at 1/2/4
requested threads. Each configuration is warmed once. Seven measured rounds
shuffle configuration order with a fixed seed, giving 84 measured runs.
Report median times and the native backprojection interquartile range from
the CSVs. Speedup uses the median serial C++ time for the same input.

The host exposed nine logical CPUs and reported an Intel Xeon Platinum 8573C.
It is a shared execution environment; its scheduling and quota were not fully
characterized. The pilot did not record actual OpenMP team sizes, physical
core placement, thermal state, or scheduler allocation. Do not interpret its
four-thread speedup as a dedicated four-core scaling result. An approximate
four-thread efficiency computed as speedup / 4 would be descriptive only.

Build flags are in the Makefile: `-O3 -std=c++17 -fno-fast-math` and OpenMP.
The current compiler is GCC 14.2.0. Exact library versions are recorded in
`results/feasibility.json`.

## Next CPU experiment

Use one reserved compute node. Record CPU model, physical/logical topology,
allocated cores, binding, compiler and flags, dependency versions, and actual
OpenMP team size. Set `OMP_DYNAMIC=FALSE`; test `OMP_PROC_BIND=close` and
`OMP_PLACES=cores` within the allocation. Record these settings with the result.

Run 1/2/4/8 threads only if at least that many cores are allocated. For example,
on a node with eight allocated cores:

```bash
export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=close
export OMP_PLACES=cores
make clean
make
make test
python3 scripts/run_feasibility.py --sizes 128 256 512 1024 --threads 1 2 4 8 --repeats 9
```

This command replaces the pilot outputs; preserve a copy first. The current
script records requested thread counts. Add measured team sizes before using
those results as final scaling evidence. Plot strong-scaling speedup for fixed
inputs, efficiency = speedup / measured threads, and runtime versus image size.
Expect work proportional to image width squared times view count for the
backprojection, without assuming that observed timings will follow perfectly.

## Planned CUDA comparison

CUDA source is not included at this stage. No GPU was available for a compiled
or executed CUDA test. The first kernel should assign one thread per output
pixel, use the same coordinate and interpolation rules, and accumulate all
angles in that thread. Begin with float64; evaluate float32 separately if useful.

| Measurement | Required treatment |
| --- | --- |
| Correctness | Compare full images against the serial result before timing; inspect absolute error; use declared tolerances |
| Precision | Compare like precision; label float32 as a separate experiment |
| Kernel time | CUDA events around the kernel, synchronize the final event [6] |
| Transfer-inclusive backprojection | Include host-to-device copies, launch, synchronization, and device-to-host copy |
| Complete in-memory FBP | Include the shared filter and transfer-inclusive backprojection; state whether allocation is included |
| Reused-device-buffer case | Optional separate experiment with its reuse assumptions stated explicitly |
| CPU/GPU baseline | Use the same input and native serial C++, and report the best measured OpenMP result alongside it |

Initial float64 target: maximum absolute difference <= 1e-8 against serial
C++ on the phantom inputs. This is a proposed acceptance tolerance, not a
measured result. Warm up each configuration and use repeated runs with a
reported spread. Never report an estimate or kernel-only speedup as the
complete reconstruction speedup.

## GPU access on USC Discovery

USC's official guides describe requesting a GPU allocation with
`salloc --partition=gpu --ntasks=1 --gpus-per-task=1`, adding appropriate CPU,
memory, time, and account options [7]. Check available resources and modules
for the user's allocation rather than hard-coding a GPU model or CUDA version.
Run `python3 scripts/check_environment.py` on the allocated node and save its
output. These are instructions for the next stage; no cluster job was submitted.

## Quality study

The existing 256 x 256 images use nested sets of 30/90/180/360 uniformly spaced
angles. Report full-image RMSE and PSNR with data range equal to the ground
truth's max-minus-min. The sparse-view CSV also includes one illustrative
runtime per view count; those single runs are not a repeated performance
experiment. Add repeated timings before drawing a speed/quality tradeoff curve.

PSNR and RMSE measure agreement with an idealized synthetic phantom. Fewer
views here do not establish clinical dose reduction or diagnostic quality.

Reference numbers refer to `REFERENCES.md`.
