# Parallel CT Reconstruction

FP64, FP32, OpenMP, MPI and selective precision in 2D filtered backprojection.

Aditya Subramanian | CSCI596 | November 2026

<a name="abstract"></a>

## Walkthrough

I wanted to see how much faster I could rebuild a simulated CT image while keeping it close to a 64-bit reference. I tried splitting up the work, using 32-bit numbers, and redoing only the parts of the image that seemed to need more precision.

### 1. Rebuild a known image

I started with an image made from simple shapes and simulated the X-ray readings from 360 angles. I rebuilt it using **filtered backprojection**. First, I filtered the readings. Then, for each pixel, I added up what the different angles tell us about that location.

![Top row showing the known test image and the FP64 and FP32 reconstructions](docs/figures/reconstruction.png)

Read across the top row from the known image on the left to the 64-bit and 32-bit reconstructions. I used the known image to check how well the reconstruction worked. I used the 64-bit reconstruction to check how much changing precision affected the output.

### 2. Split up the work

Each output pixel can be calculated independently. **OpenMP** assigns rows to CPU threads. **MPI** assigns groups of rows to separate processes and gathers them at the end. **CUDA** assigns individual pixels to GPU threads, with groups of threads handling patches that need redoing.

![How OpenMP, MPI, and CUDA refinement divide the work](docs/figures/parallel_mapping.svg)

### 3. Measure one change at a time

A 32-bit number takes four bytes and a 64-bit number takes eight. Switching to 32-bit cut the storage for the readings, the filtered readings, and the output image together from about **6 MiB to 3 MiB**.

| What I changed | Median time before → after | Speedup |
| --- | ---: | ---: |
| On the **same T4 GPU**, FP64 → FP32 | **23.08 ms → 3.54 ms** | **6.51×** |
| On the **same CPU**, one worker → eight OpenMP threads, both FP32 | **420.68 ms → 104.25 ms** | **4.04×** |

Both comparisons used a 512 × 512 image, 360 views, and five timed runs per setting. The GPU timings include data transfers.

### 4. Try redoing just a few patches

![Redoing CT Patches](docs/figures/CSCI596_CT_Patch_Refinement.gif)

I wanted a closer match to the 64-bit result, so I divided the image into small patches and compared both precisions at **nine pixels per patch**. If the differences looked too large, I flagged the whole patch to redo in FP64. I also tried deciding up front whether it would be faster to use FP64 for the whole image.

### 5. What the patch experiment showed

I used **`1e-6`**, one millionth per pixel, to test how much it costs to match the FP64 reference closely. The patch method met that limit on the T4 test, but it redid about **98% of the image**. It took **25.69 ms** versus **23.08 ms** for FP64 throughout. In a separate test, every checked pixel agreed while **35 other pixels** went over the limit.

**What I learned.** Splitting the work and using smaller numbers helped in the timing tests. At the strict limit, checking patches added work because almost the whole image needed redoing anyway.

## Supporting details

[Full results](docs/RESULTS.md) · [Methodology](docs/METHODOLOGY.md) · [Research proposal](docs/RESEARCH_PROPOSAL.md) · [Course requirements](docs/SUBMISSION_GUIDE.md)

<details>
<summary>Setup, example commands, and reproducibility</summary>

### Run the project

The CPU path needs Linux, Python 3.11+, GNU Make and a C++17 compiler with OpenMP. This release was tested with Python 3.12 and GCC. On macOS, install GCC with OpenMP support and pass its versioned executable as `CXX`; the Linux `.so` build rule may need adjustment for your toolchain.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
make
make test
make demo
```

`make demo` saves an FP32 reconstruction and a JSON metrics file under `output/`. To select a mode explicitly:

```bash
python3 scripts/reconstruct.py --size 512 --views 360 --mode fp32 --threads 8 --compare
python3 scripts/reconstruct.py --size 256 --mode fp64 --threads 0 --compare
python3 scripts/reconstruct.py --size 256 --mode auto --threads 4 --tile 16 --tolerance 1e-6 --compare
```

`--threads 0` selects the serial C++ loop. Positive values request an OpenMP team; the actual team size is recorded. The default output is `output/reconstruction.npz`; the saved FP32 image really has dtype `float32`.

For a supplied NPZ, use `--input data/generated/ellipse_head_256_360.npz`. The supported schema is documented in [DATASETS.md](docs/DATASETS.md).

Three serialized FP32 datasets are included as well. For example:

```bash
python3 scripts/reconstruct.py --input data/generated/ellipse_head_256_360_fp32.npz --mode fp32 --compare
python3 scripts/convert_precision.py --input data/generated/ellipse_head_256_360.npz --output output/input_fp32.npz --precision fp32
```

The converter quantizes stored floating-point arrays without rescaling them, reopens the saved file, and reports the input quantization error. Geometry validation allows FP32 rounding while rejecting incompatible angle coverage.

### Tests and reproducibility

**Current local status: 33 passed, 2 skipped.** The skipped tests require CUDA hardware on this local CPU/MPI host. The separate Colab Tesla T4 run reports 34 passed and 1 MPI test skipped. Both CUDA hardware tests passed. These are separate hosts, not a single combined test-suite run. Checks cover disk chord lengths, projection mass, intensity normalization, orientation, independent NumPy agreement, FP32 dtype retention, array sizes, compensated accumulation, thread equality, partial tiles, refinement routing, the policy counterexample, MPI row assembly and CLI output.

```bash
# Recompute results, figures and this README. Existing final results are replaced.
make reproduce

# Small execution check without replacing the final benchmark files:
python3 scripts/run_experiments.py --quick --output tmp/smoke-results

# Verify input hashes and the complete repository:
python3 scripts/validate_inputs.py
python3 scripts/check_repository.py
```

`make reproduce` runs MPI measurements only when its optional executable is built, and records CUDA as unrun if no device is available. Native dependencies are compiled with `-O3`, C++17, OpenMP and fast-math disabled. The new shared CPU/CUDA expression also disables multiply-add contraction for comparable arithmetic. The local CPU/MPI package snapshot is in `requirements-tested.txt`; the separate Colab GPU versions are recorded in `results/final/colab/environment.json`.

Hardware, compiler, dependency versions, seeds, thread counts, timing scope and phantom parameters are recorded in [environment.json](results/final/environment.json). [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) gives the command and file map.

The [critical review](docs/CRITICAL_REVIEW.md) records corrected defects, the stronger benchmark comparison and the remaining limits on the research claims.

</details>

<details>
<summary>Terminology, reconstruction details, and precision modes</summary>

### Terms used here

| Term | Meaning in this project |
| --- | --- |
| FP64 / FP32 | Floating-point numbers stored in 64 / 32 bits, or 8 / 4 bytes per number. |
| FBP | Filtered backprojection: filter each projection, then combine its contribution at every image pixel. |
| Phantom | A known artificial object used to check the reconstructed image. |
| Sinogram | A table of projection measurements, indexed by view angle and detector position. |
| OpenMP / MPI | Threads sharing one process / separate processes exchanging data. Both parallelize CPU work here. |
| Tile / sentinel | A small rectangular image patch / one of the positions checked inside it. |
| Tolerance | The requested maximum absolute numerical difference from the FP64 reference. |
| CUDA | The optional NVIDIA GPU implementation. Its hardware validation is separate from CPU tests. |
| IQR | Interquartile range: the middle 50% of measured runtimes, not a confidence interval. |
| MiB | 1,048,576 bytes. Array storage is reported separately from total process memory. |

### What is implemented

| Component | Status |
| --- | --- |
| Analytical ellipse projections and phantom generation | Implemented and validated |
| NumPy reconstruction reference | Independent interpolation reference |
| Serial C++ FP64 and full FP32 | Implemented and measured |
| OpenMP FP64, FP32, Kahan FP32 and FP64 accumulation | Implemented and measured |
| MPI FP64/FP32 row decomposition | Compiled, executed and compared exactly with serial |
| Sampled tile refinement and runtime-aware fallback | Implemented and evaluated; empirical policy |
| CUDA FP64/FP32, compensated/mixed accumulation, probes and tile refinement | Compiled, validated and measured on Tesla T4 |
| CI workflow | Included for CPU and MPI; no remote CI run is claimed |

### Methodology

![Reconstruction and precision paths](docs/figures/methodology.svg)

1. Define a continuous attenuation phantom as a sum of ellipses. Calculate its line integrals analytically at uniformly spaced angles over `[0, pi)`.
2. Store the projections as an `angles x detectors` sinogram. Sample the continuous phantom separately to obtain a reference image.
3. Zero-pad each projection to a power-of-two length at least twice its detector count. Apply the ramp filter in the Fourier domain.
4. At every output pixel, linearly interpolate each filtered projection at that pixel's projected detector coordinate. Sum the contributions and multiply by `pi / number_of_views`.
5. Compare execution paths using the same geometry, input phantom, interpolation rule and intensity normalization.

For a pixel at `(x,y)` and angle `theta`, its detector coordinate is:

$$u = \frac{x\cos\theta+y\sin\theta}{\Delta s}+\frac{D-1}{2}.$$

Backprojection costs `O(M N^2)` for image width `N` and `M` views. The angle sum belongs to one pixel. This gives independent output work without shared accumulators or image reductions.

The forward simulator integrates continuous ellipses; it does not generate projections by applying the same discrete reconstruction kernel in reverse. The current geometry is 2D parallel beam with an idealized, noise-free measurement model. It is not a helical scanner controller or a clinical reconstruction package.

Full equations, coordinates and timing definitions are in [METHODOLOGY.md](docs/METHODOLOGY.md).

### FP64 to FP32 reduction

| Mode | Filter/projection arithmetic | Accumulation | Output |
| --- | --- | --- | --- |
| `fp64` | FP64 | FP64 | FP64 |
| `fp32` | FP32 | FP32 | FP32 |
| `kahan32` | FP32 | Compensated FP32 | FP32 |
| `mixed` | FP32 | FP64 | FP64 |
| `sampled` | FP64 filter; FP32 copy for the initial image | FP32, then selected FP64 work | FP64 container |
| `auto` | Same sampled path or uniform FP64 | Chosen by the runtime gate | FP64 container |

The CPU FP32 filter uses `scipy.fft`, checks the FFT result dtype, and keeps the ramp multiplication and inverse transform in single precision. The C++ kernel uses float coordinates, interpolation and sums. FP64 accumulation helps summation error but cannot undo FP32 input or coordinate rounding.

| Precision | Sinogram + filtered projections + image | Output dtype |
| --- | --- | --- |
| fp64 | 6,284,672 bytes (5.99 MiB) | float64 |
| fp32 | 3,142,336 bytes (3.00 MiB) | float32 |

These counts cover the working sinogram, filtered projections and output. The benchmark also retains an FP64 master dataset for fair comparisons; that shared source, ground truth, FFT workspace, native scratch and interpreter overhead are excluded. These are array-size counts, not a peak resident-memory measurement. The adaptive paths retain both precisions and do not have the same 50% reduction.

![Precision, array storage and reconstruction error](docs/figures/precision.png)

Two errors are reported separately: **numerical error** compares an execution path with serial FP64; **reconstruction error** compares the reconstructed image with the sampled phantom. In these experiments, discretization error is substantially larger than the difference introduced by FP32.

</details>

<details>
<summary>OpenMP, MPI, and CUDA implementation</summary>

### Parallel decomposition

#### OpenMP

Static scheduling assigns image rows to threads. Every thread reads the same projection data and writes its own pixels. The per-pixel angle order is unchanged, so thread counts preserve the serial values within each precision mode. Selective refinement distributes a compact list of disjoint tiles using dynamic scheduling.

#### MPI

Rank 0 broadcasts the filtered projections and geometry. Ranks reconstruct balanced contiguous row slabs; `MPI_Gatherv` assembles the rows. No floating-point sum across ranks is needed. Tests include a width that is not divisible by the rank count.

```bash
# Install your distribution's Open MPI development package first.
make mpi
python3 scripts/reconstruct.py --backend mpi --mode fp32 --size 512 --ranks 4 --compare
python3 scripts/benchmark_mpi.py
```

This execution host has Open MPI 5.0.7 runtime libraries without development headers. It was validated using the explicitly selected compatibility build:

```bash
make mpi MPI_RUNTIME_ONLY=1
```

That fallback is specific to the Open MPI opaque-pointer ABI and `libmpi.so.40`. Prefer the normal `mpi.h` build on other machines. MPI replicates projection data on every rank; this implementation does not solve distributed-memory storage for extremely large scans.

#### CUDA

CUDA kernels use the same pixel expression as the CPU. Uniform kernels assign one output pixel per thread. The refinement kernel assigns a selected tile to a block; device-side compaction builds the tile queue. CUDA event timings separate kernels from transfer-inclusive host wall time.

```bash
# On a compatible NVIDIA GPU machine with CUDA 12:
python3 -m pip install -r requirements-cuda.txt
python3 scripts/benchmark_cuda.py --require
python3 scripts/reconstruct.py --backend cuda --mode fp32 --size 512 --compare
```

For CUDA 13 use `cupy-cuda13x` instead of `cupy-cuda12x`; install one matching wheel.

CUDA measurements are recorded for Tesla T4. The benchmark validates output before collecting warm event and transfer-inclusive wall times. Context creation and JIT compilation are excluded. The result was recovered from a user-provided Google Colab console capture. All six recorded source hashes match this repository.

| Mode | Warm total median | IQR | Speedup vs GPU FP64 | Max error vs CPU FP64 |
| --- | --- | --- | --- | --- |
| fp64 | 23.08 ms | 22.88-23.12 ms | 1.00x | 1.87e-14 |
| fp32 | 3.54 ms | 3.48-3.69 ms | 6.51x | 2.18e-05 |
| kahan32 | 3.57 ms | 3.46-3.87 ms | 6.46x | 2.18e-05 |
| mixed | 4.73 ms | 4.70-4.87 ms | 4.88x | 2.18e-05 |
| sampled | 25.69 ms | 25.62-39.99 ms | 0.90x | 7.84e-07 |
| auto | 24.80 ms | 24.79-38.60 ms | 0.93x | 1.87e-14 |

![GPU precision and refinement results](docs/figures/cuda.png)

The separate Colab Tesla T4 run reports 34 passed and 1 MPI test skipped. Both CUDA hardware tests passed. These are separate hosts, not a single combined test-suite run.

See [COLAB_GPU_RESULTS.md](docs/COLAB_GPU_RESULTS.md) for provenance, policy behavior and timing scopes.

</details>

<details>
<summary>Patch selection and its limits</summary>

### Selective precision

![Sampled refinement and cost gate](docs/figures/precision_policy.svg)

The initial proposal used a conservative per-pixel indicator that was too expensive. The completed extension uses nine sentinel positions per tile: corners, edge midpoints and center. It evaluates FP32 and FP64 only at those positions, expands risky decisions to complete tiles, and recomputes those tiles in FP64.

The `auto` mode estimates the remaining FP32 and FP64 costs from the probe timings and flagged area. It chooses a uniform FP64 path when selective execution is predicted to cost more. All probe, decision and conversion work remains inside the measured total. The reference image used for offline evaluation is not available to the selector.

This is a heuristic policy. The standard head phantom and three fixed held-out random ellipse phantoms met the tested tolerances in the recorded runs. That observation does not certify all pixels for arbitrary inputs. A manufactured filtered-projection counterexample has zero sentinel error but a full-image error of 2.491e-06, with 35 pixels exceeding `1e-6`. Run `python3 scripts/verify_policy_limit.py` to reproduce it.

The useful research result is a measured account of this tradeoff: tight tolerances lead to widespread refinement, noisy timing estimates can change the route, and fixed FP32 or uniform FP64 can be the better choice. The project makes no universal speed or error-bound claim for the selective policy.

![Refinement fraction and policy timings](docs/figures/adaptive.png)

</details>

<details>
<summary>Full results, additional plots, and presentation files</summary>

### Results

The following table uses 512 x 512 images, 360 views, five measured repetitions per CPU configuration, and a shared host. OpenMP rows show the lowest observed median among the tested thread counts. Timed calls include conversion, validation, filtering, allocation and backprojection. Phantom generation, file I/O, plotting, imports and initial library loading are excluded.

| Mode | Execution | Actual threads | Median FBP | Speedup vs serial FP64 | Max numerical error |
| --- | --- | --- | --- | --- | --- |
| fp64 | Serial C++ | 1 | 464.54 ms | 1.00x | 0.00e+00 |
| fp64 | OpenMP | 8 | 137.96 ms | 3.37x | 0.00e+00 |
| fp32 | Serial C++ | 1 | 420.68 ms | 1.10x | 1.64e-05 |
| fp32 | OpenMP | 8 | 104.25 ms | 4.46x | 1.64e-05 |
| kahan32 | Serial C++ | 1 | 561.77 ms | 0.83x | 1.65e-05 |
| kahan32 | OpenMP | 8 | 132.28 ms | 3.51x | 1.65e-05 |
| mixed | Serial C++ | 1 | 468.49 ms | 0.99x | 1.65e-05 |
| mixed | OpenMP | 8 | 125.37 ms | 3.71x | 1.65e-05 |

![CPU thread scaling](docs/figures/scaling.png)

There are 300 CPU precision/thread runs, 120 policy runs, 40 matched policy-study baseline runs and 36 MPI runs in the current results. Configuration order is shuffled within each CPU, policy and MPI repetition. Uniform FP64/FP32 baselines are interleaved with the policies on the same phantom and thread request. Medians and interquartile ranges are retained alongside raw observations. 9 logical CPUs were visible, but no exclusive cores were allocated. Treat these as shared-host measurements.

#### Projection count

![Sparse-view reconstructions](docs/figures/sparse_views.png)

The 30/90/180-view data are evenly spaced subsets of one 360-view sinogram. Increasing view count reduces sparse-view artifacts in this phantom. These simulations do not establish clinical dose reduction or diagnostic quality.

#### MPI results

| Precision | Ranks | Native broadcast + compute + gather | Helper including startup and files |
| --- | --- | --- | --- |
| fp64 | 1 | 438.93 ms | 685.70 ms |
| fp64 | 2 | 237.24 ms | 490.31 ms |
| fp64 | 4 | 122.40 ms | 377.11 ms |
| fp32 | 1 | 416.67 ms | 656.36 ms |
| fp32 | 2 | 204.96 ms | 451.13 ms |
| fp32 | 4 | 121.80 ms | 371.87 ms |

![MPI native and complete-helper timings](docs/figures/mpi.png)

The native MPI region includes broadcast, local calculation and gather. The complete helper also includes filtering, temporary files and process startup. Compare like timing scopes; a fast compute region does not imply a faster one-shot application.

[RESULTS.md](docs/RESULTS.md) contains all policy rows and links to the raw measurements.

The [13-slide PDF presentation](presentation/Parallel_CT_Presentation.pdf) includes speaker notes as PDF comments. The [browser version](presentation/index.html) embeds its figures and works offline. [Speaker notes and storyboard](presentation/PRESENTATION.md) are included.

</details>

<details>
<summary>Previous work, proposal, and repository guide</summary>

### Previous work and contribution

FBP is established reconstruction theory. Kak and Slaney describe its foundation. ASTRA provides GPU reconstruction tools; Maass et al. studied low-precision CT representation; Nourazar and Goossens used Tensor Cores for iterative CT; Liu et al. studied efficient projection operators and interpolation precision; TomocuPy addresses low-precision processing and full-pipeline data movement.

The project contribution is the implementation and evaluation of complete precision paths, reproducible CPU/MPI comparisons, and the sampled tile-selection/cost-gate extension. The original conservative indicator, the working sampled policy, and a counterexample are preserved. A claim that this is the first such method in the literature has not been established.

Primary references and a comparison of their contributions are in [RELATED_WORK.md](docs/RELATED_WORK.md). Their reported performance numbers are not used as matched baselines for this implementation.

The short [research proposal](docs/RESEARCH_PROPOSAL.md) states the goal, specific objectives, previous work, techniques and expected results. It separates the study hypothesis from the completed measurements.

### Repository guide

| Path | Purpose |
| --- | --- |
| `src/ct_pipeline.py` | Full precision-preserving CPU FBP and policy dispatch |
| `src/ct_engine.cpp`, `src/bp_kernel.hpp` | C++/OpenMP kernels and shared pixel calculation |
| `src/ct_mpi.cpp`, `src/ct_mpi.py` | MPI row decomposition and Python launcher |
| `src/ct_cuda.cu`, `src/ct_cuda.py` | CUDA kernels, FFT path and timing wrapper |
| `src/ct_reference.py` | Phantom generation and NumPy numerical reference |
| `src/precision_backproject.cpp` | Original conservative-indicator baseline |
| `scripts/` | Reconstruction, benchmarks, figures, docs and verification |
| `tests/` | Numerical, routing, integration and hardware-dependent tests |
| `data/config/`, `data/generated/` | Phantom configuration, small input files and hashes |
| `results/final/` | Current raw data, summaries and execution status |
| `docs/figures/` | All landing-page plots and architecture diagrams |
| `docs/RESEARCH_PROPOSAL.md` | Short proposal with the five required sections and submission status |
| `docs/CRITICAL_REVIEW.md` | Audit findings, corrections and remaining limits |
| `docs/COLAB_GPU_RESULTS.md` | GPU validation, precision results, provenance and remaining comparisons |
| `docs/SUBMISSION_GUIDE.md` | Course requirement mapping, reading order and research-planning checklist |
| `docs/archive/2026-11-18/` | Original proposal and early feasibility notes |
| `.github/workflows/ci.yml` | CPU and MPI CI definitions |

The small inputs are generated from custom analytical phantoms. No patient images are included. Contributions and reuse are covered by the [MIT license](LICENSE); use [CITATION.cff](CITATION.cff) for project attribution.

</details>

## Abstract

CT reconstruction combines X-ray measurements from many angles to form an image. Repeating that calculation for every pixel takes time and memory. This project studies that cost using simulated 2D parallel-beam measurements of known test objects, called phantoms, and filtered backprojection (FBP).

The implementation compares FP64 (64-bit floating point) with FP32 (32-bit floating point) through the complete calculation. OpenMP divides the image among CPU threads; MPI divides it among processes. The course extension checks nine positions in each small image patch, or tile, and recomputes selected tiles in FP64. A timing estimate chooses between selective execution and a uniform FP64 pass.

**Measured result:** at 512 x 512 with 360 views, FP32 with 8 OpenMP threads is 4.46x faster than serial FP64 on this shared host. Reducing precision alone gives 1.10x serial speedup. Threading FP32 gives 4.04x over serial FP32. The three main arrays occupy 50% fewer bytes, with a maximum numerical difference of 1.644e-05 from FP64.

The selective method meets the tested phantom tolerances but gives no consistent acceleration over matched FP64 baselines. A constructed counterexample also shows that nine sample positions cannot guarantee accuracy at every pixel. The practical result is a measured comparison of when lower precision helps and when selection overhead outweighs its benefit.

On the separately measured Tesla T4, warm FP64 reconstruction takes 23.08 ms and FP32 takes 3.54 ms at 512 x 512, 360 views. This is 6.51x for FP64-to-FP32 reduction on the same GPU, including transfers. Maximum FP32 difference from its same-session CPU FP64 reference is 2.176e-05. It is not a CPU-to-GPU speedup.

![Phantom, reconstructions and numerical error](docs/figures/reconstruction.png)

For a short reading path, start with the [research proposal](docs/RESEARCH_PROPOSAL.md), then the [presentation](presentation/Parallel_CT_Presentation.pdf). The [submission guide](docs/SUBMISSION_GUIDE.md) maps the work to the supplied course requirements.

## Contents

- [Terms used here](#terms-used-here)
- [Run the project](#run-the-project)
- [What is implemented](#what-is-implemented)
- [Methodology](#methodology)
- [FP64 to FP32 reduction](#fp64-to-fp32-reduction)
- [Parallel decomposition](#parallel-decomposition)
- [Selective precision](#selective-precision)
- [Results](#results)
- [Previous work and contribution](#previous-work-and-contribution)
- [Tests and reproducibility](#tests-and-reproducibility)
- [Critical review](docs/CRITICAL_REVIEW.md)
- [Course requirements and reading guide](docs/SUBMISSION_GUIDE.md)
- [Repository guide](#repository-guide)

## Terms used here

| Term | Meaning in this project |
| --- | --- |
| FP64 / FP32 | Floating-point numbers stored in 64 / 32 bits, or 8 / 4 bytes per number. |
| FBP | Filtered backprojection: filter each projection, then combine its contribution at every image pixel. |
| Phantom | A known artificial object used to check the reconstructed image. |
| Sinogram | A table of projection measurements, indexed by view angle and detector position. |
| OpenMP / MPI | Threads sharing one process / separate processes exchanging data. Both parallelize CPU work here. |
| Tile / sentinel | A small rectangular image patch / one of the positions checked inside it. |
| Tolerance | The requested maximum absolute numerical difference from the FP64 reference. |
| CUDA | The optional NVIDIA GPU implementation. Its hardware validation is separate from CPU tests. |
| IQR | Interquartile range: the middle 50% of measured runtimes, not a confidence interval. |
| MiB | 1,048,576 bytes. Array storage is reported separately from total process memory. |

## Run the project

The CPU path needs Linux, Python 3.11+, GNU Make and a C++17 compiler with OpenMP. This release was tested with Python 3.12 and GCC. On macOS, install GCC with OpenMP support and pass its versioned executable as `CXX`; the Linux `.so` build rule may need adjustment for your toolchain.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
make
make test
make demo
```

`make demo` saves an FP32 reconstruction and a JSON metrics file under `output/`. To select a mode explicitly:

```bash
python3 scripts/reconstruct.py --size 512 --views 360 --mode fp32 --threads 8 --compare
python3 scripts/reconstruct.py --size 256 --mode fp64 --threads 0 --compare
python3 scripts/reconstruct.py --size 256 --mode auto --threads 4 --tile 16 --tolerance 1e-6 --compare
```

`--threads 0` selects the serial C++ loop. Positive values request an OpenMP team; the actual team size is recorded. The default output is `output/reconstruction.npz`; the saved FP32 image really has dtype `float32`.

For a supplied NPZ, use `--input data/generated/ellipse_head_256_360.npz`. The supported schema is documented in [DATASETS.md](docs/DATASETS.md).

Three serialized FP32 datasets are included as well. For example:

```bash
python3 scripts/reconstruct.py --input data/generated/ellipse_head_256_360_fp32.npz --mode fp32 --compare
python3 scripts/convert_precision.py --input data/generated/ellipse_head_256_360.npz --output output/input_fp32.npz --precision fp32
```

The converter quantizes stored floating-point arrays without rescaling them, reopens the saved file, and reports the input quantization error. Geometry validation allows FP32 rounding while rejecting incompatible angle coverage.

## What is implemented

| Component | Status |
| --- | --- |
| Analytical ellipse projections and phantom generation | Implemented and validated |
| NumPy reconstruction reference | Independent interpolation reference |
| Serial C++ FP64 and full FP32 | Implemented and measured |
| OpenMP FP64, FP32, Kahan FP32 and FP64 accumulation | Implemented and measured |
| MPI FP64/FP32 row decomposition | Compiled, executed and compared exactly with serial |
| Sampled tile refinement and runtime-aware fallback | Implemented and evaluated; empirical policy |
| CUDA FP64/FP32, compensated/mixed accumulation, probes and tile refinement | Compiled, validated and measured on Tesla T4 |
| CI workflow | Included for CPU and MPI; no remote CI run is claimed |

## Methodology

![Reconstruction and precision paths](docs/figures/methodology.svg)

1. Define a continuous attenuation phantom as a sum of ellipses. Calculate its line integrals analytically at uniformly spaced angles over `[0, pi)`.
2. Store the projections as an `angles x detectors` sinogram. Sample the continuous phantom separately to obtain a reference image.
3. Zero-pad each projection to a power-of-two length at least twice its detector count. Apply the ramp filter in the Fourier domain.
4. At every output pixel, linearly interpolate each filtered projection at that pixel's projected detector coordinate. Sum the contributions and multiply by `pi / number_of_views`.
5. Compare execution paths using the same geometry, input phantom, interpolation rule and intensity normalization.

For a pixel at `(x,y)` and angle `theta`, its detector coordinate is:

$$u = \frac{x\cos\theta+y\sin\theta}{\Delta s}+\frac{D-1}{2}.$$

Backprojection costs `O(M N^2)` for image width `N` and `M` views. The angle sum belongs to one pixel. This gives independent output work without shared accumulators or image reductions.

The forward simulator integrates continuous ellipses; it does not generate projections by applying the same discrete reconstruction kernel in reverse. The current geometry is 2D parallel beam with an idealized, noise-free measurement model. It is not a helical scanner controller or a clinical reconstruction package.

Full equations, coordinates and timing definitions are in [METHODOLOGY.md](docs/METHODOLOGY.md).

## FP64 to FP32 reduction

| Mode | Filter/projection arithmetic | Accumulation | Output |
| --- | --- | --- | --- |
| `fp64` | FP64 | FP64 | FP64 |
| `fp32` | FP32 | FP32 | FP32 |
| `kahan32` | FP32 | Compensated FP32 | FP32 |
| `mixed` | FP32 | FP64 | FP64 |
| `sampled` | FP64 filter; FP32 copy for the initial image | FP32, then selected FP64 work | FP64 container |
| `auto` | Same sampled path or uniform FP64 | Chosen by the runtime gate | FP64 container |

The CPU FP32 filter uses `scipy.fft`, checks the FFT result dtype, and keeps the ramp multiplication and inverse transform in single precision. The C++ kernel uses float coordinates, interpolation and sums. FP64 accumulation helps summation error but cannot undo FP32 input or coordinate rounding.

| Precision | Sinogram + filtered projections + image | Output dtype |
| --- | --- | --- |
| fp64 | 6,284,672 bytes (5.99 MiB) | float64 |
| fp32 | 3,142,336 bytes (3.00 MiB) | float32 |

These counts cover the working sinogram, filtered projections and output. The benchmark also retains an FP64 master dataset for fair comparisons; that shared source, ground truth, FFT workspace, native scratch and interpreter overhead are excluded. These are array-size counts, not a peak resident-memory measurement. The adaptive paths retain both precisions and do not have the same 50% reduction.

![Precision, array storage and reconstruction error](docs/figures/precision.png)

Two errors are reported separately: **numerical error** compares an execution path with serial FP64; **reconstruction error** compares the reconstructed image with the sampled phantom. In these experiments, discretization error is substantially larger than the difference introduced by FP32.

## Parallel decomposition

![Rows, MPI slabs and refinement tiles](docs/figures/parallel_mapping.svg)

### OpenMP

Static scheduling assigns image rows to threads. Every thread reads the same projection data and writes its own pixels. The per-pixel angle order is unchanged, so thread counts preserve the serial values within each precision mode. Selective refinement distributes a compact list of disjoint tiles using dynamic scheduling.

### MPI

Rank 0 broadcasts the filtered projections and geometry. Ranks reconstruct balanced contiguous row slabs; `MPI_Gatherv` assembles the rows. No floating-point sum across ranks is needed. Tests include a width that is not divisible by the rank count.

```bash
# Install your distribution's Open MPI development package first.
make mpi
python3 scripts/reconstruct.py --backend mpi --mode fp32 --size 512 --ranks 4 --compare
python3 scripts/benchmark_mpi.py
```

This execution host has Open MPI 5.0.7 runtime libraries without development headers. It was validated using the explicitly selected compatibility build:

```bash
make mpi MPI_RUNTIME_ONLY=1
```

That fallback is specific to the Open MPI opaque-pointer ABI and `libmpi.so.40`. Prefer the normal `mpi.h` build on other machines. MPI replicates projection data on every rank; this implementation does not solve distributed-memory storage for extremely large scans.

### CUDA

CUDA kernels use the same pixel expression as the CPU. Uniform kernels assign one output pixel per thread. The refinement kernel assigns a selected tile to a block; device-side compaction builds the tile queue. CUDA event timings separate kernels from transfer-inclusive host wall time.

```bash
# On a compatible NVIDIA GPU machine with CUDA 12:
python3 -m pip install -r requirements-cuda.txt
python3 scripts/benchmark_cuda.py --require
python3 scripts/reconstruct.py --backend cuda --mode fp32 --size 512 --compare
```

For CUDA 13 use `cupy-cuda13x` instead of `cupy-cuda12x`; install one matching wheel.

CUDA measurements are recorded for Tesla T4. The benchmark validates output before collecting warm event and transfer-inclusive wall times. Context creation and JIT compilation are excluded. The result was recovered from a user-provided Google Colab console capture. All six recorded source hashes match this repository.

| Mode | Warm total median | IQR | Speedup vs GPU FP64 | Max error vs CPU FP64 |
| --- | --- | --- | --- | --- |
| fp64 | 23.08 ms | 22.88-23.12 ms | 1.00x | 1.87e-14 |
| fp32 | 3.54 ms | 3.48-3.69 ms | 6.51x | 2.18e-05 |
| kahan32 | 3.57 ms | 3.46-3.87 ms | 6.46x | 2.18e-05 |
| mixed | 4.73 ms | 4.70-4.87 ms | 4.88x | 2.18e-05 |
| sampled | 25.69 ms | 25.62-39.99 ms | 0.90x | 7.84e-07 |
| auto | 24.80 ms | 24.79-38.60 ms | 0.93x | 1.87e-14 |

![GPU precision and refinement results](docs/figures/cuda.png)

The separate Colab Tesla T4 run reports 34 passed and 1 MPI test skipped. Both CUDA hardware tests passed. These are separate hosts, not a single combined test-suite run.

See [COLAB_GPU_RESULTS.md](docs/COLAB_GPU_RESULTS.md) for provenance, policy behavior and timing scopes.

## Selective precision

![Sampled refinement and cost gate](docs/figures/precision_policy.svg)

The initial proposal used a conservative per-pixel indicator that was too expensive. The completed extension uses nine sentinel positions per tile: corners, edge midpoints and center. It evaluates FP32 and FP64 only at those positions, expands risky decisions to complete tiles, and recomputes those tiles in FP64.

The `auto` mode estimates the remaining FP32 and FP64 costs from the probe timings and flagged area. It chooses a uniform FP64 path when selective execution is predicted to cost more. All probe, decision and conversion work remains inside the measured total. The reference image used for offline evaluation is not available to the selector.

This is a heuristic policy. The standard head phantom and three fixed held-out random ellipse phantoms met the tested tolerances in the recorded runs. That observation does not certify all pixels for arbitrary inputs. A manufactured filtered-projection counterexample has zero sentinel error but a full-image error of 2.491e-06, with 35 pixels exceeding `1e-6`. Run `python3 scripts/verify_policy_limit.py` to reproduce it.

The useful research result is a measured account of this tradeoff: tight tolerances lead to widespread refinement, noisy timing estimates can change the route, and fixed FP32 or uniform FP64 can be the better choice. The project makes no universal speed or error-bound claim for the selective policy.

![Refinement fraction and policy timings](docs/figures/adaptive.png)

## Results

The following table uses 512 x 512 images, 360 views, five measured repetitions per CPU configuration, and a shared host. OpenMP rows show the lowest observed median among the tested thread counts. Timed calls include conversion, validation, filtering, allocation and backprojection. Phantom generation, file I/O, plotting, imports and initial library loading are excluded.

| Mode | Execution | Actual threads | Median FBP | Speedup vs serial FP64 | Max numerical error |
| --- | --- | --- | --- | --- | --- |
| fp64 | Serial C++ | 1 | 464.54 ms | 1.00x | 0.00e+00 |
| fp64 | OpenMP | 8 | 137.96 ms | 3.37x | 0.00e+00 |
| fp32 | Serial C++ | 1 | 420.68 ms | 1.10x | 1.64e-05 |
| fp32 | OpenMP | 8 | 104.25 ms | 4.46x | 1.64e-05 |
| kahan32 | Serial C++ | 1 | 561.77 ms | 0.83x | 1.65e-05 |
| kahan32 | OpenMP | 8 | 132.28 ms | 3.51x | 1.65e-05 |
| mixed | Serial C++ | 1 | 468.49 ms | 0.99x | 1.65e-05 |
| mixed | OpenMP | 8 | 125.37 ms | 3.71x | 1.65e-05 |

![CPU thread scaling](docs/figures/scaling.png)

There are 300 CPU precision/thread runs, 120 policy runs, 40 matched policy-study baseline runs and 36 MPI runs in the current results. Configuration order is shuffled within each CPU, policy and MPI repetition. Uniform FP64/FP32 baselines are interleaved with the policies on the same phantom and thread request. Medians and interquartile ranges are retained alongside raw observations. 9 logical CPUs were visible, but no exclusive cores were allocated. Treat these as shared-host measurements.

### Projection count

![Sparse-view reconstructions](docs/figures/sparse_views.png)

The 30/90/180-view data are evenly spaced subsets of one 360-view sinogram. Increasing view count reduces sparse-view artifacts in this phantom. These simulations do not establish clinical dose reduction or diagnostic quality.

### MPI results

| Precision | Ranks | Native broadcast + compute + gather | Helper including startup and files |
| --- | --- | --- | --- |
| fp64 | 1 | 438.93 ms | 685.70 ms |
| fp64 | 2 | 237.24 ms | 490.31 ms |
| fp64 | 4 | 122.40 ms | 377.11 ms |
| fp32 | 1 | 416.67 ms | 656.36 ms |
| fp32 | 2 | 204.96 ms | 451.13 ms |
| fp32 | 4 | 121.80 ms | 371.87 ms |

![MPI native and complete-helper timings](docs/figures/mpi.png)

The native MPI region includes broadcast, local calculation and gather. The complete helper also includes filtering, temporary files and process startup. Compare like timing scopes; a fast compute region does not imply a faster one-shot application.

[RESULTS.md](docs/RESULTS.md) contains all policy rows and links to the raw measurements.

The [13-slide PDF presentation](presentation/Parallel_CT_Presentation.pdf) includes speaker notes as PDF comments. The [browser version](presentation/index.html) embeds its figures and works offline. [Speaker notes and storyboard](presentation/PRESENTATION.md) are included.

## Previous work and contribution

FBP is established reconstruction theory. Kak and Slaney describe its foundation. ASTRA provides GPU reconstruction tools; Maass et al. studied low-precision CT representation; Nourazar and Goossens used Tensor Cores for iterative CT; Liu et al. studied efficient projection operators and interpolation precision; TomocuPy addresses low-precision processing and full-pipeline data movement.

The project contribution is the implementation and evaluation of complete precision paths, reproducible CPU/MPI comparisons, and the sampled tile-selection/cost-gate extension. The original conservative indicator, the working sampled policy, and a counterexample are preserved. A claim that this is the first such method in the literature has not been established.

Primary references and a comparison of their contributions are in [RELATED_WORK.md](docs/RELATED_WORK.md). Their reported performance numbers are not used as matched baselines for this implementation.

The short [research proposal](docs/RESEARCH_PROPOSAL.md) states the goal, specific objectives, previous work, techniques and expected results. It separates the study hypothesis from the completed measurements.

## Tests and reproducibility

**Current local status: 33 passed, 2 skipped.** The skipped tests require CUDA hardware on this local CPU/MPI host. The separate Colab Tesla T4 run reports 34 passed and 1 MPI test skipped. Both CUDA hardware tests passed. These are separate hosts, not a single combined test-suite run. Checks cover disk chord lengths, projection mass, intensity normalization, orientation, independent NumPy agreement, FP32 dtype retention, array sizes, compensated accumulation, thread equality, partial tiles, refinement routing, the policy counterexample, MPI row assembly and CLI output.

```bash
# Recompute results, figures and this README. Existing final results are replaced.
make reproduce

# Small execution check without replacing the final benchmark files:
python3 scripts/run_experiments.py --quick --output tmp/smoke-results

# Verify input hashes and the complete repository:
python3 scripts/validate_inputs.py
python3 scripts/check_repository.py
```

`make reproduce` runs MPI measurements only when its optional executable is built, and records CUDA as unrun if no device is available. Native dependencies are compiled with `-O3`, C++17, OpenMP and fast-math disabled. The new shared CPU/CUDA expression also disables multiply-add contraction for comparable arithmetic. The local CPU/MPI package snapshot is in `requirements-tested.txt`; the separate Colab GPU versions are recorded in `results/final/colab/environment.json`.

Hardware, compiler, dependency versions, seeds, thread counts, timing scope and phantom parameters are recorded in [environment.json](results/final/environment.json). [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) gives the command and file map.

The [critical review](docs/CRITICAL_REVIEW.md) records corrected defects, the stronger benchmark comparison and the remaining limits on the research claims.

## Repository guide

| Path | Purpose |
| --- | --- |
| `src/ct_pipeline.py` | Full precision-preserving CPU FBP and policy dispatch |
| `src/ct_engine.cpp`, `src/bp_kernel.hpp` | C++/OpenMP kernels and shared pixel calculation |
| `src/ct_mpi.cpp`, `src/ct_mpi.py` | MPI row decomposition and Python launcher |
| `src/ct_cuda.cu`, `src/ct_cuda.py` | CUDA kernels, FFT path and timing wrapper |
| `src/ct_reference.py` | Phantom generation and NumPy numerical reference |
| `src/precision_backproject.cpp` | Original conservative-indicator baseline |
| `scripts/` | Reconstruction, benchmarks, figures, docs and verification |
| `tests/` | Numerical, routing, integration and hardware-dependent tests |
| `data/config/`, `data/generated/` | Phantom configuration, small input files and hashes |
| `results/final/` | Current raw data, summaries and execution status |
| `docs/figures/` | All landing-page plots and architecture diagrams |
| `docs/RESEARCH_PROPOSAL.md` | Short proposal with the five required sections and submission status |
| `docs/CRITICAL_REVIEW.md` | Audit findings, corrections and remaining limits |
| `docs/COLAB_GPU_RESULTS.md` | GPU validation, precision results, provenance and remaining comparisons |
| `docs/SUBMISSION_GUIDE.md` | Course requirement mapping, reading order and research-planning checklist |
| `docs/archive/2026-11-18/` | Original proposal and early feasibility notes |
| `.github/workflows/ci.yml` | CPU and MPI CI definitions |

The small inputs are generated from custom analytical phantoms. No patient images are included. Contributions and reuse are covered by the [MIT license](LICENSE); use [CITATION.cff](CITATION.cff) for project attribution. No remote GitHub repository or CI execution is implied by this source archive.
