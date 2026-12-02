#!/usr/bin/env python3
"""Generate the landing page and results documentation from recorded measurements."""
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ct_reference import ROOT
from import_colab_run import cuda_tables, write_cuda_tables


def read_csv(name):
    with (ROOT/"results/final"/name).open() as f:return list(csv.DictReader(f))


def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join("---" for _ in headers)+" |"]+
                     ["| "+" | ".join(map(str,r))+" |" for r in rows])


def main():
    folder=ROOT/"results/final"
    cpu=read_csv("cpu_summary.csv");adaptive=read_csv("adaptive_summary.csv")
    baselines=read_csv("policy_baseline_summary.csv")
    env=json.loads((folder/"environment.json").read_text())
    tests=json.loads((folder/"test_status.json").read_text())
    cuda=json.loads((folder/"cuda_status.json").read_text())
    mpi_status=json.loads((folder/"mpi_status.json").read_text())
    counter=json.loads((folder/"policy_counterexample.json").read_text())
    gpu_measured=bool(cuda.get('hardware_validated'))
    gpu_raw,gpu_summary=cuda_tables(cuda)
    write_cuda_tables(cuda,folder)
    gpu_rows={r['mode']:r for r in gpu_summary}
    imported_colab=cuda.get('provenance',{}).get('origin')=='user_provided_colab_console'
    colab_tests=json.loads((folder/'colab/test_status.json').read_text()) if imported_colab else None
    colab_env=json.loads((folder/'colab/environment.json').read_text()) if imported_colab else None
    gpu_test_note=(f"The separate Colab {cuda['gpu']} run reports {colab_tests['passed']} passed and {colab_tests['skipped']} MPI test skipped. Both CUDA hardware tests passed. These are separate hosts, not a single combined test-suite run." if imported_colab else '')
    mpi_note='Compiled, executed and compared exactly with serial' if mpi_status['status']=='measured' else 'Implemented; optional MPI benchmark not run in this result set'
    skip_note='The skipped tests require CUDA hardware on this local CPU/MPI host.' if all('CUDA' in r['reason'] for r in tests['skip_reasons']) else 'Skip reasons and optional backend requirements are recorded in test_status.json.'
    gpu_status='Compiled, validated and measured on '+cuda.get('gpu','the recorded GPU') if gpu_measured else 'Implemented; CPU host mapping checked; CUDA compilation and hardware tests not run here'
    gpu_note=('CUDA measurements are recorded for '+cuda.get('gpu','the GPU')+'. The benchmark validates output before collecting warm event and transfer-inclusive wall times. Context creation and JIT compilation are excluded.' if gpu_measured else 'This host has no usable NVIDIA GPU/CuPy backend. The repository includes executable CUDA source and host mapping checks, but no measured GPU speedup or successful NVRTC compilation is claimed. `results/final/cuda_status.json` records `not_run`; the hardware tests are skipped.')
    gpu_results=table(['Mode','Warm total median','Max error vs CPU FP64'],[[r['mode'],f"{r['median_total_ms']:.2f} ms",f"{r['numerical_vs_cpu_fp64']['max_abs']:.2e}"] for r in cuda.get('results',[])]) if gpu_measured else 'CUDA source shares the pixel expression with the CPU and passes a CPU-host index-mapping harness. Hardware tests were skipped because no device/CuPy was available. The kernels were not compiled by NVRTC on this machine. No GPU acceleration number is reported. `benchmark_cuda.py --require` provides the validation and measurement entry point for a GPU host.'
    if gpu_measured:
        gpu_results=table(['Mode','Warm total median','IQR','Speedup vs GPU FP64','Max error vs CPU FP64'],
            [[r['mode'],f"{r['median_total_ms']:.2f} ms",f"{r['q25_ms']:.2f}-{r['q75_ms']:.2f} ms",f"{r['speedup_vs_gpu_fp64']:.2f}x",f"{r['max_abs_worst_run']:.2e}"] for r in gpu_summary])
        gpu_note+=(' The result was recovered from a user-provided Google Colab console capture. All six recorded source hashes match this repository.' if imported_colab else '')
        gpu_abstract=(f"On the separately measured {cuda['gpu']}, warm FP64 reconstruction takes {gpu_rows['fp64']['median_total_ms']:.2f} ms and FP32 takes {gpu_rows['fp32']['median_total_ms']:.2f} ms at {cuda['size']} x {cuda['size']}, {cuda['views']} views. This is {gpu_rows['fp32']['speedup_vs_gpu_fp64']:.2f}x for FP64-to-FP32 reduction on the same GPU, including transfers. Maximum FP32 difference from its same-session CPU FP64 reference is {gpu_rows['fp32']['max_abs_worst_run']:.3e}. It is not a CPU-to-GPU speedup.")
    else:
        gpu_abstract='CUDA source is included; device compilation and execution remain unvalidated in the current result set.'
    top=max(int(r["size"]) for r in cpu)
    def row(mode,threads):return next(r for r in cpu if int(r["size"])==top and r["mode"]==mode and int(r["threads"])==threads)
    h=row("fp64",0);l=row("fp32",0)
    best=min([r for r in cpu if int(r["size"])==top and r["mode"]=="fp32" and int(r["threads"])>0],key=lambda r:float(r["median_ms"]))
    chosen=[]
    for mode in ["fp64","fp32","kahan32","mixed"]:
        chosen.append(row(mode,0))
        chosen.append(min([r for r in cpu if int(r["size"])==top and r["mode"]==mode and int(r["threads"])>0],key=lambda r:float(r["median_ms"])))
    main_table=table(["Mode","Execution","Actual threads","Median FBP","Speedup vs serial FP64","Max numerical error"],
        [[r["mode"],"Serial C++" if r["threads"]=="0" else "OpenMP",r["actual_threads"],f"{float(r['median_ms']):.2f} ms",f"{float(r['speedup_vs_serial_fp64']):.2f}x",f"{float(r['max_abs']):.2e}"] for r in chosen])
    memory_table=table(["Precision","Sinogram + filtered projections + image","Output dtype"],
        [[r["mode"],f"{int(r['principal_buffer_bytes']):,} bytes ({int(r['principal_buffer_bytes'])/2**20:.2f} MiB)",r["output_dtype"]] for r in [h,l]])
    adaptive_table=table(["Phantom","Policy","Tolerance","Median FBP","Speedup vs matched FP64","Max error, worst run","Violating pixels","FP64 fallback runs"],
        [[r["case"],r["mode"],r["tolerance"],f"{float(r['median_ms']):.2f} ms",f"{float(r['speedup_vs_uniform_fp64']):.2f}x",f"{float(r['max_abs_worst_run']):.2e}",r["violating_pixels_worst_run"],f"{r['fp64_fallback_runs']}/{r['repeats']}"] for r in adaptive])
    baseline_table=table(['Phantom','Uniform mode','Actual threads','Median FBP','IQR','Max error vs FP64'],
        [[r['case'],r['mode'],r['actual_threads'],f"{float(r['median_ms']):.2f} ms",f"{float(r['q25_ms']):.2f}-{float(r['q75_ms']):.2f} ms",f"{float(r['max_abs_worst_run']):.2e}"] for r in baselines])
    mpi_table="MPI was not executed in this environment. See `results/final/mpi_status.json`."
    if mpi_status["status"]=="measured":
        mpi=read_csv("mpi_summary.csv")
        mpi_table=table(["Precision","Ranks","Native broadcast + compute + gather","Helper including startup and files"],
            [[r["precision"],r["ranks"],f"{float(r['native_median_ms']):.2f} ms",f"{float(r['helper_median_ms']):.2f} ms"] for r in mpi if int(r["size"])==top])
    values={"TOP":str(top),"CPU_TABLE":main_table,"MEMORY_TABLE":memory_table,
        "BEST_SPEEDUP":f"{float(best['speedup_vs_serial_fp64']):.2f}","BEST_THREADS":best["actual_threads"],
        "PRECISION_SPEEDUP":f"{float(h['median_ms'])/float(l['median_ms']):.2f}",
        "THREAD_SPEEDUP":f"{float(best['thread_speedup']):.2f}","FP32_ERROR":f"{float(l['max_abs']):.3e}",
        "CPU_RUNS":str(env['cpu_runs']),"ADAPTIVE_RUNS":str(env['adaptive_runs']),
        "BASELINE_RUNS":str(env['policy_baseline_runs']),"BASELINE_TABLE":baseline_table,
        "MPI_RUNS":str(mpi_status.get('runs',0)),"PASSED":str(tests['passed']),"SKIPPED":str(tests['skipped']),
        "VISIBLE_CPUS":str(len(env['affinity']) if env['affinity'] else env['logical_cpus_visible']),
        "GPU_STATUS":gpu_status,"GPU_NOTE":gpu_note,"GPU_RESULTS":gpu_results,
        "GPU_TEST_NOTE":gpu_test_note,"GPU_ABSTRACT":gpu_abstract,"GPU_CALLS":str(len(gpu_raw)),
        "DECK_SLIDES":str(13 if gpu_measured else 12),
        "GPU_LIMIT_NOTE":('The GPU observations cover the recorded phantom and device; same-session CPU timings have not been supplied for a CPU/GPU speedup comparison.' if imported_colab else ('Use matched same-machine baselines when interpreting these GPU measurements.' if gpu_measured else 'Device compilation and measurement are required before claiming GPU performance.')),
        "MPI_STATUS":mpi_note,"SKIP_NOTE":skip_note,
        "CPU":env['cpu'],"COMPILER":env['compiler'],"NUMPY":env['numpy'],"SCIPY":env['scipy'],
        "MPI_TABLE":mpi_table,"ADAPTIVE_TABLE":adaptive_table,
        "COUNTER_ERROR":f"{counter['max_full_image_error']:.3e}","COUNTER_PIXELS":str(counter['violating_pixels'])}
    def write(path,template):
        for key,value in values.items():template=template.replace("@@"+key+"@@",value)
        if "@@" in template:raise ValueError("Unresolved documentation placeholder")
        (ROOT/path).write_text(template.strip()+"\n")

    if gpu_measured and imported_colab:
        environment_table=table(['Field','Captured value'],[[key,colab_env[key]] for key in
            ['gpu','cupy','cuda_toolkit','nvidia_driver','python_major_minor','numpy','scipy']]) if imported_colab else 'Hardware details are recorded in cuda_status.json.'
        tests_table=table(['Environment','Passed','Skipped','Interpretation'],[
            ['Local CPU/MPI host',tests['passed'],tests['skipped'],'GPU tests skipped on that host'],
            ['Colab '+cuda['gpu'],colab_tests['passed'],colab_tests['skipped'],'Both CUDA tests passed; optional MPI executable absent']]) if imported_colab else gpu_test_note
        cli_path=folder/'colab/reconstruction_fp32.json'
        cli=json.loads(cli_path.read_text()) if imported_colab and cli_path.exists() else None
        cli_note=(f"The separate CLI reconstruction reports {cli['reconstruction_seconds']*1000:.2f} ms total, with {cli['filter_seconds']*1000:.2f} ms in filtering. It is a separate invocation rather than the five-call benchmark median. Use the repeated benchmark median for the warm comparison; keep the individual CLI result in its own record." if cli else 'Individual CLI invocations and warmed repeated benchmarks have separate timing records.')
        write('docs/COLAB_GPU_RESULTS.md',f'''
# GPU validation and precision results

The GPU data were supplied as a Google Colab console capture. The complete benchmark JSON and test transcript were parsed from it, and all six recorded source hashes match this repository. This import is distinct from execution on the local CPU/MPI machine. The [capture](../results/final/colab/console_capture.txt), [environment](../results/final/colab/environment.json), [test outcomes](../results/final/colab/test_status.json), and [benchmark JSON](../results/final/cuda_status.json) retain that provenance.

## Captured environment

{environment_table}

The console prints a session clock without a timezone. No precise UTC execution timestamp is inferred. The Python patch version, CPU model and dedicated CPU allocation were not captured.

## Repeated benchmark

The workload is {cuda['size']} x {cuda['size']} pixels and {cuda['views']} views, with {cuda['repeats']} measured calls per mode. The six mode orders are shuffled within each repetition. Total times are warm transfer-inclusive host wall times, including filtering, allocation, launches, synchronization and output download. Context and reconstruction-kernel JIT setup occur before the timed calls.

{gpu_results}

![GPU timing and numerical error](figures/cuda.png)

Full FP32 takes {gpu_rows['fp32']['median_total_ms']:.2f} ms versus {gpu_rows['fp64']['median_total_ms']:.2f} ms for GPU FP64, a {gpu_rows['fp32']['speedup_vs_gpu_fp64']:.2f}x precision speedup on the same device. Maximum FP32 error against the same-session CPU FP64 reference is {gpu_rows['fp32']['max_abs_worst_run']:.3e}. GPU FP64 differs from that reference by {gpu_rows['fp64']['max_abs_worst_run']:.3e}. These are numerical comparisons for the supplied synthetic phantom, not clinical quality conclusions.

The IQR and all raw calls are preserved. Early calls are slower than later calls in this capture; the median does not imply steady or exclusive GPU scheduling.

## Selective precision

At tolerance {cuda['policy_tolerance']:.0e}, sampled refinement recomputes {100*gpu_rows['sampled']['refined_pixel_fraction_median']:.2f}% of pixels in FP64. It has zero recorded tolerance violations and maximum error {gpu_rows['sampled']['max_abs_worst_run']:.3e}, but takes {gpu_rows['sampled']['median_total_ms']:.2f} ms. Uniform FP64 is faster in this case. The auto route selects uniform FP64 in {gpu_rows['auto']['fp64_fallback_runs']}/{cuda['repeats']} calls and takes {gpu_rows['auto']['median_total_ms']:.2f} ms after paying for its probes. These results expose the policy's overhead.

## Test outcomes

{tests_table}

The suites are separate runs on separate hosts. Their passed counts must not be added and presented as one test run. The Colab log explicitly records successful FP64/FP32 device agreement and partial-tile refinement tests.

## Single invocation versus repeated timings

{cli_note}

## Remaining comparison

No same-session Colab CPU timing study was supplied. The earlier CPU/MPI timings came from another host, so dividing them by these GPU times would not isolate GPU acceleration. A CPU/GPU speedup requires matched workloads and complete timing scopes collected in the same Colab session. The FP64-to-FP32 GPU comparison above is already supported.

To reproduce the import from the packaged capture, run `python3 scripts/import_colab_run.py --input results/final/colab/console_capture.txt`, then regenerate figures and documents. `make reproduce` runs new measurements and may replace imported GPU status with `not_run` on a machine without CUDA; preserve the supplied evidence before comparing a new run.
''')
    elif gpu_measured:
        write('docs/COLAB_GPU_RESULTS.md', '# GPU results\n\n'+gpu_note+'\n\n'+gpu_results+'\n\nThese tables compare precisions on the recorded GPU. Match timing scopes and execution environments before deriving CPU/GPU speedups.')
    else:
        write('docs/COLAB_GPU_RESULTS.md','# GPU results\n\nNo measured GPU result is selected in this result set. See `results/final/cuda_status.json`.')

    write("docs/SUBMISSION_GUIDE.md",r'''
# Submission and reading guide

This guide maps the project to the supplied proposal instructions and the course handout `FinalNote.pdf`. The handout asks for a written report or repository plus a presentation (page 1), recommends a problem-finding-significance narrative (pages 2-3), and gives ten research-planning questions (page 6). The repository contains a completed programming study and a short proposal for its selective-precision extension.

## Read the project in this order

1. Read the [README abstract and terms](../README.md#abstract) for the question, main findings and vocabulary.
2. Read the [research proposal](RESEARCH_PROPOSAL.md) for the extension and the five required sections.
3. Use the [presentation](../presentation/Parallel_CT_Presentation.pdf) and [speaker notes](../presentation/PRESENTATION.md) to follow the argument visually.
4. Use [METHODOLOGY.md](METHODOLOGY.md), [RESULTS.md](RESULTS.md) and [RELATED_WORK.md](RELATED_WORK.md) for equations, full comparisons and primary references.
5. Follow [REPRODUCIBILITY.md](REPRODUCIBILITY.md) to build and check the program.

## Explicit proposal requirements

| Required element | Where it is addressed |
| --- | --- |
| Goal | Proposal: Goal. Reduce reconstruction cost while measuring the numerical change. |
| Specific objectives | Proposal: Specific objectives. Four implementable, measurable tasks. |
| Current knowledge / previous work | Proposal: Current state of knowledge and previous work; full citations in RELATED_WORK.md. |
| Techniques to be used | Proposal: Techniques to be used. FBP, FP32/FP64, OpenMP/MPI, sampled tiles and runtime fallback. |
| Expected results | Proposal: Expected results. Hypotheses are separate from the measured outcomes in RESULTS.md. |

## Research-planning questions from the handout

The primary syllabus match is Topic 2: MPI versus OpenMP programming, decomposition and scalability analysis, and data-parallel accelerator programming with CUDA. Topic 6 scripting wrappers is also represented by the Python-to-native interfaces. CT is the scientific application used to demonstrate these techniques. The separately recorded Colab run supplies device evidence for the CUDA portion.

| Question | Project answer and evidence |
| --- | --- |
| Main goal | Compare reconstruction runtime, array storage and numerical accuracy across precision and parallel execution choices. |
| Tangible benefits | FP32 halves the storage of the three main arrays. The saved CPU comparison measures @@BEST_SPEEDUP@@x combined precision/thread speedup; this is a shared-host observation. |
| Technical difficulty | FP32 affects coordinates, interpolation and sums. Checking precision and recomputing pixels also costs time. |
| Main approach | Matched full-precision baselines, independent output pixels, nine sample checks per tile, and a runtime decision. |
| How the approach addresses the difficulty | Sparse probes replace expensive per-pixel selection work; the runtime decision can choose a uniform FP64 pass. Measured overhead and failures are retained. |
| Specific contribution | The sampled tile selector, parallel refinement and runtime gate are the course extension. Literature-wide first-method novelty is not claimed. |
| Possible other applications | The comparison and measurement workflow could be adapted to other reconstruction operators after separate numerical validation. |
| How progress is measured | Numerical error, tolerance violations, recomputed area, dtype, array bytes and repeated total runtime against matched baselines. |
| Accomplished work | CPU/MPI implementation, @@CPU_RUNS@@ CPU calls, @@ADAPTIVE_RUNS@@ policy calls, @@BASELINE_RUNS@@ matched baseline calls and @@MPI_RUNS@@ MPI calls. @@GPU_CALLS@@ GPU calls are recorded separately. Local tests: @@PASSED@@ passed, @@SKIPPED@@ skipped. @@GPU_TEST_NOTE@@ |
| Remaining work and schedule | The proposal gives a follow-up plan for same-session CPU/GPU comparisons and broader device experiments. Completed GPU validation and remaining comparisons are distinguished. |

## Report and presentation checks

The README serves as the written report and landing page. The @@DECK_SLIDES@@-slide PDF includes the problem, previous work, method, parallel decomposition, precision comparison, results and significance. Speaker notes explain the calculations, recorded GPU validation and remaining comparisons. The storyboard is included as the handout recommends on page 7.

The package credits Aditya Subramanian. The handout's separate requirement to delineate each team member's role applies to team submissions; this package lists one author and makes no claims about additional teammates.

The scope remains explicit: the data are synthetic 2D parallel-beam projections, and the selective method has no general error guarantee or consistent measured acceleration. CUDA status: @@GPU_STATUS@@. The [critical review](CRITICAL_REVIEW.md) records the numerical and benchmark checks behind these statements.
''')

    write("README.md",r'''
# Parallel CT Reconstruction

FP64, FP32, OpenMP, MPI and selective precision in 2D filtered backprojection.

Aditya Subramanian | CSCI596 | November 2026

## Abstract

CT reconstruction combines X-ray measurements from many angles to form an image. Repeating that calculation for every pixel takes time and memory. This project studies that cost using simulated 2D parallel-beam measurements of known test objects, called phantoms, and filtered backprojection (FBP).

The implementation compares FP64 (64-bit floating point) with FP32 (32-bit floating point) through the complete calculation. OpenMP divides the image among CPU threads; MPI divides it among processes. The course extension checks nine positions in each small image patch, or tile, and recomputes selected tiles in FP64. A timing estimate chooses between selective execution and a uniform FP64 pass.

**Measured result:** at @@TOP@@ x @@TOP@@ with 360 views, FP32 with @@BEST_THREADS@@ OpenMP threads is @@BEST_SPEEDUP@@x faster than serial FP64 on this shared host. Reducing precision alone gives @@PRECISION_SPEEDUP@@x serial speedup. Threading FP32 gives @@THREAD_SPEEDUP@@x over serial FP32. The three main arrays occupy 50% fewer bytes, with a maximum numerical difference of @@FP32_ERROR@@ from FP64.

The selective method meets the tested phantom tolerances but gives no consistent acceleration over matched FP64 baselines. A constructed counterexample also shows that nine sample positions cannot guarantee accuracy at every pixel. The practical result is a measured comparison of when lower precision helps and when selection overhead outweighs its benefit.

@@GPU_ABSTRACT@@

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
| MPI FP64/FP32 row decomposition | @@MPI_STATUS@@ |
| Sampled tile refinement and runtime-aware fallback | Implemented and evaluated; empirical policy |
| CUDA FP64/FP32, compensated/mixed accumulation, probes and tile refinement | @@GPU_STATUS@@ |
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

@@MEMORY_TABLE@@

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

@@GPU_NOTE@@

@@GPU_RESULTS@@

![GPU precision and refinement results](docs/figures/cuda.png)

@@GPU_TEST_NOTE@@

See [COLAB_GPU_RESULTS.md](docs/COLAB_GPU_RESULTS.md) for provenance, policy behavior and timing scopes.

## Selective precision

![Sampled refinement and cost gate](docs/figures/precision_policy.svg)

The initial proposal used a conservative per-pixel indicator that was too expensive. The completed extension uses nine sentinel positions per tile: corners, edge midpoints and center. It evaluates FP32 and FP64 only at those positions, expands risky decisions to complete tiles, and recomputes those tiles in FP64.

The `auto` mode estimates the remaining FP32 and FP64 costs from the probe timings and flagged area. It chooses a uniform FP64 path when selective execution is predicted to cost more. All probe, decision and conversion work remains inside the measured total. The reference image used for offline evaluation is not available to the selector.

This is a heuristic policy. The standard head phantom and three fixed held-out random ellipse phantoms met the tested tolerances in the recorded runs. That observation does not certify all pixels for arbitrary inputs. A manufactured filtered-projection counterexample has zero sentinel error but a full-image error of @@COUNTER_ERROR@@, with @@COUNTER_PIXELS@@ pixels exceeding `1e-6`. Run `python3 scripts/verify_policy_limit.py` to reproduce it.

The useful research result is a measured account of this tradeoff: tight tolerances lead to widespread refinement, noisy timing estimates can change the route, and fixed FP32 or uniform FP64 can be the better choice. The project makes no universal speed or error-bound claim for the selective policy.

![Refinement fraction and policy timings](docs/figures/adaptive.png)

## Results

The following table uses @@TOP@@ x @@TOP@@ images, 360 views, five measured repetitions per CPU configuration, and a shared host. OpenMP rows show the lowest observed median among the tested thread counts. Timed calls include conversion, validation, filtering, allocation and backprojection. Phantom generation, file I/O, plotting, imports and initial library loading are excluded.

@@CPU_TABLE@@

![CPU thread scaling](docs/figures/scaling.png)

There are @@CPU_RUNS@@ CPU precision/thread runs, @@ADAPTIVE_RUNS@@ policy runs, @@BASELINE_RUNS@@ matched policy-study baseline runs and @@MPI_RUNS@@ MPI runs in the current results. Configuration order is shuffled within each CPU, policy and MPI repetition. Uniform FP64/FP32 baselines are interleaved with the policies on the same phantom and thread request. Medians and interquartile ranges are retained alongside raw observations. @@VISIBLE_CPUS@@ logical CPUs were visible, but no exclusive cores were allocated. Treat these as shared-host measurements.

### Projection count

![Sparse-view reconstructions](docs/figures/sparse_views.png)

The 30/90/180-view data are evenly spaced subsets of one 360-view sinogram. Increasing view count reduces sparse-view artifacts in this phantom. These simulations do not establish clinical dose reduction or diagnostic quality.

### MPI results

@@MPI_TABLE@@

![MPI native and complete-helper timings](docs/figures/mpi.png)

The native MPI region includes broadcast, local calculation and gather. The complete helper also includes filtering, temporary files and process startup. Compare like timing scopes; a fast compute region does not imply a faster one-shot application.

[RESULTS.md](docs/RESULTS.md) contains all policy rows and links to the raw measurements.

The [@@DECK_SLIDES@@-slide PDF presentation](presentation/Parallel_CT_Presentation.pdf) includes speaker notes as PDF comments. The [browser version](presentation/index.html) embeds its figures and works offline. [Speaker notes and storyboard](presentation/PRESENTATION.md) are included.

## Previous work and contribution

FBP is established reconstruction theory. Kak and Slaney describe its foundation. ASTRA provides GPU reconstruction tools; Maass et al. studied low-precision CT representation; Nourazar and Goossens used Tensor Cores for iterative CT; Liu et al. studied efficient projection operators and interpolation precision; TomocuPy addresses low-precision processing and full-pipeline data movement.

The project contribution is the implementation and evaluation of complete precision paths, reproducible CPU/MPI comparisons, and the sampled tile-selection/cost-gate extension. The original conservative indicator, the working sampled policy, and a counterexample are preserved. A claim that this is the first such method in the literature has not been established.

Primary references and a comparison of their contributions are in [RELATED_WORK.md](docs/RELATED_WORK.md). Their reported performance numbers are not used as matched baselines for this implementation.

The short [research proposal](docs/RESEARCH_PROPOSAL.md) states the goal, specific objectives, previous work, techniques and expected results. It separates the study hypothesis from the completed measurements.

## Tests and reproducibility

**Current local status: @@PASSED@@ passed, @@SKIPPED@@ skipped.** @@SKIP_NOTE@@ @@GPU_TEST_NOTE@@ Checks cover disk chord lengths, projection mass, intensity normalization, orientation, independent NumPy agreement, FP32 dtype retention, array sizes, compensated accumulation, thread equality, partial tiles, refinement routing, the policy counterexample, MPI row assembly and CLI output.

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
''')

    write("docs/METHODOLOGY.md",r'''
# Methodology

## Geometry and forward data

The image has `N x N` pixel centers in the square `[-1,1] x [-1,1]`. Array rows increase downward. Coordinates are

$$x_j=(j-(N-1)/2)\Delta x,\qquad y_i=((N-1)/2-i)\Delta x,\qquad\Delta x=2/N.$$

Angles are `theta_k = k pi/M`, with no duplicated endpoint. The centered detector spacing is `Delta s = Delta x`. The detector count `D = 2 ceil(sqrt(2)/Delta x)+1` covers the square's projected extent.

For an ellipse of amplitude `A`, semiaxes `a,b`, center `(x0,y0)` and rotation `phi`, define

$$r_\theta^2=a^2\cos^2(\theta-\phi)+b^2\sin^2(\theta-\phi),\qquad s_0=x_0\cos\theta+y_0\sin\theta.$$

Its exact continuous line integral is

$$p_\theta(s)=\frac{2Aab}{r_\theta}\sqrt{\max(1-((s-s_0)/r_\theta)^2,0)}.$$

The simulator sums ellipse contributions. It samples the image independently at pixel centers, so forward data are not generated using the reconstruction interpolation kernel.

## Ramp filter and inverse calculation

Each projection is zero-padded to the next power of two at least `2D`. With spatial frequency measured in cycles per coordinate unit,

$$q_\theta=\mathcal F^{-1}\{|f|\mathcal F[p_\theta]\}.$$

The implementation keeps the original detector interval after inversion. Linear interpolation of `q` is evaluated at

$$u_{ijk}=\frac{x_j\cos\theta_k+y_i\sin\theta_k}{\Delta s}+\frac{D-1}{2}.$$

Outside the detector interval the contribution is zero. The reconstructed image is

$$\hat I_{ij}=\frac{\pi}{M}\sum_{k=0}^{M-1}\operatorname{lerp}(q_k,u_{ijk}).$$

Uniform-disk amplitude and chord-length tests verify the normalization, rather than fitting an output scale. The method assumes uniform full 180-degree parallel-beam coverage. Fan-beam, cone-beam and helical data need different geometry and weighting.

## Precision paths

The full FP32 path converts projection data before filtering. `scipy.fft` retains complex64/float32 FFT arrays. The ramp, inverse FFT, trigonometric coefficients, coordinates, interpolation, accumulation and final image are FP32. The FP64 path performs the corresponding numerical stages in FP64.

`kahan32` adds compensated accumulation. `mixed` stores/filter/interpolates in FP32 but accumulates into FP64. These variants isolate accumulation from errors introduced earlier in the pipeline. Mixed precision is not automatically more accurate at every pixel because coordinate and interpolation errors remain.

The selective paths share an FP64 filter, retain an FP32 projection copy, and return an FP64 container containing a mixture of retained FP32 values and FP64 recomputations. Their storage requirements differ from the uniform paths.

## Parallel work

OpenMP uses static row scheduling for complete images and a dynamic compact tile queue for refinement. A pixel's angle sum is local and has the same ordering as serial code. MPI replicates projections, distributes disjoint row ranges, and uses Gatherv to assemble results. CUDA uniform kernels map flattened pixel indices to threads; selected refinement tiles map to blocks. The shared header holds the pixel arithmetic.

## Sampled selection and runtime gate

For every tile, compare FP32 and FP64 evaluations at its corners, edge midpoints and center. Mark the whole tile if `max_sample_error * safety > tolerance`. The default safety factor is 8; it is a fixed heuristic, not a confidence level. No full FP64 reference image is computed by the selector.

Let `f` be the flagged pixel fraction. Extrapolate complete FP32/FP64 compute costs from the timed probes. The approximate remaining selective cost is `T32 + f*T64`. The auto route chooses uniform FP64 if this is at least `0.95*T64`, or if tolerance is zero. Probe and decision costs are already incurred and remain in the measured total; they are not removed from results. The gate runs before the full FP32 image pass.

The CUDA implementation compacts selected IDs on the device. The CPU implementation uses a NumPy ID array and dynamic OpenMP scheduling. The gate is a timing heuristic, and shared-host timer noise can change its choice between repetitions.

## Why this is not an error bound

Finite sentinel samples cannot rule out a larger error between sampled locations. A manufactured filtered-projection operator input gives zero sampled difference but a maximum full-image difference of @@COUNTER_ERROR@@, including @@COUNTER_PIXELS@@ pixels above `1e-6`. The exact input and measured result are in `results/final/policy_counterexample.json` and `scripts/verify_policy_limit.py`. This is an operator-level stress case, not a physical scan.

The benchmark phantoms provide empirical accuracy observations. A certified method would need bounds covering all interpolation cells and floating-point stages, or full verification that changes the cost. This implementation makes neither guarantee.

## Metrics and timing

Numerical error uses the serial FP64 result as a discrete reference: maximum absolute difference, RMSE and relative L2 error. Phantom quality uses the sampled analytical image, with PSNR data range `max(truth)-min(truth)`. These metrics answer different questions.

CPU total time includes input checks, conversion, filtering, output allocation, backprojection and policy work. Library loading, data generation, I/O and plotting are excluded. FFT workers are held at one; the explicit OpenMP team controls backprojection parallelism.

MPI native time includes distribution, computation and gathering. Its helper time additionally includes filtering, process startup and temporary files. CUDA event times cover GPU operations; transfer-inclusive host wall time includes filtering, allocation, launches, synchronization and downloads after context/JIT warm-up. Execution status and available measurements are reported in [RESULTS.md](RESULTS.md).
''')

    write("docs/RESULTS.md",r'''
# Results

The current result set is under `results/final/`. Earlier files directly under `results/` belong to the November 18 feasibility study and are not combined with the current benchmark.

## CPU precision and threading

@@CPU_TABLE@@

At @@TOP@@ x @@TOP@@, the combined FP32/thread benefit is @@BEST_SPEEDUP@@x over serial FP64. The precision-only serial comparison is @@PRECISION_SPEEDUP@@x; FP32 threading alone is @@THREAD_SPEEDUP@@x. All numerical errors compare with serial FP64 using the same input. These are medians, not best-case runs.

@@MEMORY_TABLE@@

Array counts are not peak RSS; FFT workspace and shared source/ground-truth data are excluded. See `cpu_summary.csv` for all sizes and thread counts, and `cpu_raw.csv` for every measured call.

## Sampled precision and the cost gate

Uniform baselines were timed on every phantom with the same image width and thread request as the policies. All eight configurations (two baselines and six policy/tolerance settings) were shuffled together within each repetition. These baseline measurements belong to the policy experiment; the separate CPU scaling experiment was collected at a different time.

@@BASELINE_TABLE@@

@@ADAPTIVE_TABLE@@

Speedup below 1 means the policy was slower than its matched uniform FP64 baseline. Uniform FP32 is an admissible accuracy baseline only when its observed numerical error meets the requested tolerance. Speedups versus both uniform precisions are retained in `adaptive_summary.csv`.

The head phantom is the development example. Seeds 17, 29 and 41 define separate fixed random ellipse phantoms; their exact ellipse parameters are saved in environment.json. The fixed safety factor was not fitted to those test phantoms. Repeated calls provide timing observations, not independent statistical samples of clinical cases.

The recorded phantom cases met their requested numerical tolerances. Tight targets caused widespread refinement, and the timing gate often selected FP64. Some routes changed across repetitions because estimates use measured probe times. These results do not establish a universal acceleration.

An independent manufactured operator case defeats sentinel sampling: zero sampled error, @@COUNTER_ERROR@@ full-image error, @@COUNTER_PIXELS@@ violating pixels at tolerance 1e-6. It is recorded explicitly rather than treated as a successful certification.

## MPI

@@MPI_TABLE@@

All measured MPI images match their same-precision serial images exactly. The native timing excludes file I/O and startup; the helper timing includes both. Raw calls are in `mpi_raw.csv`.

## CUDA

@@GPU_NOTE@@

@@GPU_RESULTS@@

@@GPU_TEST_NOTE@@

The GPU table compares precisions on the same device. The CPU/MPI table comes from another host, so their timing ratios are not reported as CPU/GPU speedups. See [COLAB_GPU_RESULTS.md](COLAB_GPU_RESULTS.md).

## Execution conditions

- CPU: @@CPU@@.
- Compiler: @@COMPILER@@.
- NumPy @@NUMPY@@ and SciPy @@SCIPY@@.
- @@VISIBLE_CPUS@@ logical CPUs were visible; no exclusive-core allocation or CPU quota was established.
- @@CPU_RUNS@@ CPU calls, @@ADAPTIVE_RUNS@@ policy calls, @@BASELINE_RUNS@@ matched baseline calls, @@MPI_RUNS@@ MPI calls.
- Five repetitions per CPU/policy setting and three per MPI setting.
- Local CPU/MPI tests: @@PASSED@@ passed and @@SKIPPED@@ CUDA-dependent tests skipped.
- Separate GPU evidence: @@GPU_CALLS@@ measured calls. @@GPU_TEST_NOTE@@

Median and interquartile range summarize the CPU measurements. Shared-host interference, short probe timings and scheduling variation limit transferability. The phantom and numerical results are reproducible; hardware timing values are machine-dependent.
''')

    write("docs/CRITICAL_REVIEW.md",r'''
# Critical review

The audited repository passes @@PASSED@@ local tests, with @@SKIPPED@@ optional hardware tests skipped. @@GPU_TEST_NOTE@@ CPU and MPI numerical results are supported by the supplied synthetic experiments. The project remains a study of idealized 2D parallel-beam reconstruction; its evidence does not establish clinical performance or a literature-wide first method.

## Defects and weaknesses corrected

| Finding | Correction | Verification |
| --- | --- | --- |
| Refinement IDs were converted to int32 before validation. Fractional IDs could be truncated, and a large integer such as 2^32 could wrap to another tile. | Validate integer type, range and uniqueness before conversion. | Regression cases cover fractional, duplicate, negative, NaN, oversized and wrapping IDs. |
| NaN error metrics could bypass a comparison such as `error > tolerance`, and unequal image shapes could broadcast silently. | Require finite real images of identical nonempty shape before computing metrics. CUDA also rejects non-finite output. | Regression checks cover NaN, infinity, complex values, empty arrays and broadcastable mismatches. The malformed-metric regressions run locally; regular device outputs are covered by the separate CUDA hardware tests. |
| Complex projection or angle arrays could lose imaginary values during conversion. | Reject complex arrays at dataset and native-wrapper boundaries. Require the documented real FP32/FP64 dataset schema. | A complex-sinogram regression and direct-wrapper validation checks pass. |
| The older native wrapper allowed non-finite spacing to reach C++ coordinate/index arithmetic. | Validate spacing, image size and thread count before the native call. | NaN/infinite-spacing regressions pass. |
| NumPy could append `.npz` to an output path while the CLI reported a different filename. | Require the exact `.npz` extension before writing reconstruction or converted input files. | CLI checks reject missing and uppercase extensions without leaving files. |
| Policy configurations were timed in fixed order, without repeated uniform baselines for every test phantom. | Shuffle the six policy settings and two uniform baselines together within every phantom/repetition. Report matched baseline medians, quartiles and policy speedups. | @@ADAPTIVE_RUNS@@ policy calls and @@BASELINE_RUNS@@ interleaved baseline calls are retained. Every repetition contains each configuration once. |
| The repository checker did not recompute MPI tables or verify all quartiles/speedup ratios. | Recompute CPU, policy, baseline and MPI aggregates from raw rows; require unique repetitions and source hashes. MPI settings are shuffled as well. | @@CPU_RUNS@@ CPU and @@MPI_RUNS@@ MPI measurements pass aggregate and provenance checks. |
| A failed optional-backend benchmark could leave an earlier success status looking current. | MPI marks an active/interrupted run before measuring. CUDA records running/failed states and validates every measured output when hardware is available. | The repository checker rejects incomplete backend states. Device test status is documented separately from the local CPU/MPI suite. |
| The pipeline diagram did not state that MPI supports only uniform FP64/FP32. | Label backend mode support directly in the diagram. | The README support table, CLI restrictions and diagram agree. |

The timing study was rerun after the input and benchmark corrections. The 60 CPU size/mode/thread configurations preserve the earlier numerical errors, output dtypes and main-array counts exactly. Updated timings replace the previous snapshot; timing changes are not presented as a new algorithmic optimization.

## Claims that remain limited

- **Precision benefit:** the saved FP32 path uses half the bytes for the working sinogram, filtered projections and image. This is not a peak-process-memory measurement. The benchmark retains an FP64 source dataset, and selective reconstruction retains both precisions.
- **CPU scaling:** the fastest tested FP32 setting at @@TOP@@ x @@TOP@@ gives @@BEST_SPEEDUP@@x over serial FP64 in this run. Precision alone gives @@PRECISION_SPEEDUP@@x. The host is shared and has no established exclusive-core allocation; these are observed medians, not portable speedup guarantees.
- **Selective precision:** all recorded head/random-ellipse tolerance settings have zero final violating pixels. Finite probes still cannot certify unsampled pixels. The manufactured counterexample has @@COUNTER_PIXELS@@ violations at tolerance 1e-6. Matched baselines show that selection overhead can outweigh saved FP64 work.
- **Research contribution:** sampled tile selection, parallel refinement and the runtime gate are the course extension. FBP, GPU tomography and lower-precision reconstruction already have prior work. The references identify overlap rather than certify first-of-its-kind novelty.
- **CUDA:** @@GPU_STATUS@@. @@GPU_LIMIT_NOTE@@
- **Data and scanner scope:** inputs are analytical, noise-free parallel-beam phantoms. Fan-beam, cone-beam, helical acquisition, 3D volumes, detector calibration, measurement noise and clinical validation are outside the implemented experiment.
- **CI:** the workflow and action versions were inspected, but no remote GitHub Actions run is claimed.

## Evidence and reproduction

The [results](RESULTS.md) contain the matched comparisons. The [methodology](METHODOLOGY.md) defines the geometry, normalization, precision and timing scopes. The [previous-work review](RELATED_WORK.md) links primary sources. The [proposal](RESEARCH_PROPOSAL.md) contains the five required sections and separates expected outcomes from measurements.

Run `make test`, `python3 scripts/validate_inputs.py`, and `python3 scripts/check_repository.py --numerical` for numerical and result checks. `make reproduce` replaces the current measurements and regenerates the figures, documentation and presentation. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for optional MPI/CUDA setup and timing details.
''')

    write("docs/REPRODUCIBILITY.md",r'''
# Reproducing the project

## Environment

Use Python 3.11+ and a GNU-compatible C++17/OpenMP compiler on Linux. `requirements.txt` contains supported dependency ranges; `requirements-tested.txt` contains the local CPU/MPI versions. The separately captured Colab GPU environment is in `results/final/colab/environment.json`. No patient data or external dataset download is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-tested.txt
make all
make mpi        # optional, needs Open MPI headers and libraries
make reproduce
```

On this host, MPI was built with `make mpi MPI_RUNTIME_ONLY=1` because only Open MPI 5.0.7 runtime libraries were present. The runtime-only compatibility declarations are specific to Open MPI/libmpi.so.40. Standard development headers are the recommended path elsewhere.

`make reproduce` replaces current results and generated documentation. Preserve a copy before comparing runs. It executes tests, CPU/policy experiments, optional MPI experiments, CUDA availability/benchmarks, the manufactured policy counterexample, figures, documentation and repository verification.

## Saved measurements

| File | Contents |
| --- | --- |
| `results/final/cpu_raw.csv` | Every timed CPU reconstruction |
| `results/final/cpu_summary.csv` | Median, quartiles, speedup, dtype, array bytes and accuracy |
| `results/final/adaptive_raw.csv` | Policy routes, probe/refinement work and tolerance violations per call |
| `results/final/adaptive_summary.csv` | Policy summaries and fallback counts |
| `results/final/policy_baseline_raw.csv`, `policy_baseline_summary.csv` | Interleaved uniform FP64/FP32 baselines for each policy-study phantom |
| `results/final/quality_vs_views.csv` | Phantom RMSE/PSNR and numerical error at each view count |
| `results/final/mpi_raw.csv`, `mpi_summary.csv` | MPI native and process-helper timing scopes |
| `results/final/environment.json` | Versions, CPU visibility, seeds, exact phantom parameters and experiment settings |
| `results/final/policy_counterexample.json` | Manufactured case demonstrating the policy's limitation |
| `results/final/test_status.json` | Actual local test counts and reasons for skips |
| `results/final/cuda_status.json`, `mpi_status.json` | Executed/unrun backend status |
| `results/final/cuda_raw.csv`, `cuda_summary.csv` | GPU calls and independently checkable aggregates |
| `results/final/colab/` | Supplied console capture, recorded environment, test outcomes and single-call metrics |

## Other checks

```bash
make test
python3 scripts/validate_inputs.py
python3 scripts/check_repository.py
python3 scripts/run_experiments.py --quick --output tmp/smoke-results
```

The quick run uses smaller inputs and fewer repetitions; its output directory should be separate from the saved final benchmark. Full input NPZ hashes are under `data/generated/manifest.json`. Numerical phantom generation is deterministic. Compressed archive hashes describe saved bytes and may change when regenerated even if arrays are identical.

## GPU reproduction

Install the CuPy wheel matching your CUDA toolkit and driver. Run `python3 scripts/benchmark_cuda.py --require` before making GPU performance claims. It compiles the kernels through NVRTC, validates output against CPU FP64, warms each mode, then records event and transfer-inclusive wall times. Default CUDA setup/JIT initialization is outside warm measurement scope. Do not treat the CPU host mapping harness as GPU validation.

## Reusing the source on GitHub

Place the contents of the `parallel-ct` directory at the root of your repository. README image and document links are relative and work from that root. The CI definitions are included under `.github/workflows/`. Configure your own Git identity and remote, then commit and push normally. This deliverable does not create a remote repository or invent a GitHub URL.
''')

    write("docs/RELATED_WORK.md",r'''
# Previous work and project contribution

Primary sources were checked during the project. The table identifies overlap; it is not an exhaustive novelty certification. No third-party reconstruction toolbox was used to produce the measured timing baselines.

| Work | Relevant established result | Relationship to this project |
| --- | --- | --- |
| Kak and Slaney, *Principles of Computerized Tomographic Imaging* (1988; SIAM 2001). [Author-hosted book](https://slaney.org/pct/pct-toc.html) | Theory of projections, Fourier reconstruction and FBP. | Foundation of the reconstruction algorithm. |
| van Aarle et al., *Fast and flexible X-ray tomography using the ASTRA toolbox*, Optics Express 24, 25129-25147 (2016). [DOI](https://doi.org/10.1364/OE.24.025129), [official FBP CUDA documentation](https://astra-toolbox.com/docs/algs/FBP_CUDA.html) | Established GPU projection and reconstruction primitives. | GPU FBP is established; this small implementation is not claimed to beat ASTRA. |
| Maass, Baer and Kachelriess, *CT image reconstruction with half precision floating-point values*, Medical Physics 38 Suppl. 1, S95 (2011). [DOI](https://doi.org/10.1118/1.3528218) | Lower-precision CT representations and accuracy effects. | Precision reduction alone is not a new research idea. The abstract was available; publisher full text was not accessible during the review. |
| Nourazar and Goossens, *Accelerating iterative CT reconstruction algorithms using Tensor Cores*, J. Real-Time Image Processing 18, 1979-1991 (2021). [Paper](https://link.springer.com/article/10.1007/s11554-020-01069-5) | Mixed-precision matrix operations and data organization for iterative CT. | Our direct pixel-driven FBP uses local precision decisions rather than a system-matrix Tensor Core approach. |
| Liu et al., *GPU-based Branchless Distance-Driven Projection and Backprojection*, IEEE TCI 3(4), 617-632 (2017). [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5761753/), [DOI](https://doi.org/10.1109/TCI.2017.2675705) | GPU operator optimization and interpolation precision analysis. | Coordinate/interpolation error must be separated from summation error. |
| Nikitin, *TomocuPy: efficient GPU-based tomographic reconstruction with asynchronous data processing*, J. Synchrotron Radiation 30, 179-191 (2023). [Paper](https://journals.iucr.org/s/issues/2023/01/00/mo5264/index.html) | Low-precision tomography and overlapped full-pipeline processing. | Motivates honest measurement of data movement and complete execution costs. |
| Higham, *The Accuracy of Floating Point Summation*, SIAM J. Scientific Computing 14, 783-799 (1993). [Author paper](https://nhigham.com/wp-content/uploads/2023/10/high93s.pdf), [DOI](https://doi.org/10.1137/0914050) | Analysis of summation error and alternative summation methods. | Basis for compensated/mixed accumulation comparisons; it does not supply a bound on every CT interpolation stage. |
| NVIDIA, [Floating Point and IEEE 754](https://docs.nvidia.com/cuda/floating-point/index.html) | Effects of arithmetic ordering, precision and fused operations. | CPU/GPU comparisons require stated compiler and precision settings. |
| SciPy, [FFT documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.fft.html) | FFTs in single and double precision. | The full FP32 filter uses a precision-preserving FFT API. |

## What this project adds

The repository implements matched precision paths and parallel decompositions, preserves the raw observations, and adds an executable sampled tile-selection policy with a runtime gate. It evaluates that policy on development/test phantoms and records a manufactured input that exposes its lack of a general error guarantee.

The extension is a course-project contribution. FBP, GPU tomography, lower precision, compensated summation and selective numerical work all have substantial prior art. A literature-wide claim that this particular combination is the first has not been established. Comparisons against full toolboxes would require matching their geometry, filter, normalization, precision and timing scope; their published speedups are not direct baselines here.
''')
    write('docs/DATASETS.md',r'''
# Datasets

The repository uses custom analytical ellipse phantoms, with arbitrary coordinate and attenuation units. They are synthetic objects rather than patient scans or the standard Shepp-Logan phantom. `data/config/ellipse_head.json` records the eight additive ellipses.

## Packaged inputs

| Image | Views | Sinogram shape | Files |
| --- | --- | --- | --- |
| 128 x 128 | 360 | 360 x 183 | `ellipse_head_128_360.npz`, `ellipse_head_128_360_fp32.npz` |
| 256 x 256 | 360 | 360 x 365 | `ellipse_head_256_360.npz`, `ellipse_head_256_360_fp32.npz` |
| 512 x 512 | 360 | 360 x 727 | `ellipse_head_512_360.npz`, `ellipse_head_512_360_fp32.npz` |

The original files use FP64. The matching FP32 files quantize floating-point arrays without intensity rescaling. `manifest.json` and `precision_manifest.json` record full byte hashes, dimensions and dtypes. The precision manifest also records maximum sinogram quantization error. Every file was reopened using `allow_pickle=False` and verified.

## NPZ schema

| Key | Meaning |
| --- | --- |
| `image` | Sampled ground-truth image, rows downward |
| `sinogram` | Continuous-ellipse line integrals in `[angle, detector]` order |
| `angles` | Uniform angles in radians over `[0, pi)` |
| `detectors` | Centered detector coordinates |
| `pixel_spacing`, `detector_spacing` | Positive scalar spacings |
| `ellipses` | Amplitude, semiaxes, center coordinates, rotation in degrees |
| `geometry` | String `2d_parallel_beam` |
| `data_kind` | String `synthetic_analytic_line_integrals` |

Geometry validation accounts for the rounding of FP32 coordinates while checking full angular coverage, array dimensions, centering and spacing. The field of view remains `[-1,1]` in each image direction. A generic reconstructed DICOM image is not a substitute for a projection sinogram.

## Experiment phantoms

The final head phantom is normalized to a unit sampled range. The policy experiment also uses fixed random ellipse phantoms with seeds 17, 29 and 41. Their complete parameters are stored in `results/final/environment.json`. The fixed policy safety factor was not tuned on those test phantoms. Sparse-view experiments select evenly spaced rows from the same 360-view sinogram.

The forward model has no detector blur, scatter, noise or scanner-motion effects. Its purpose is reproducible numerical and performance evaluation. No patient images are included. The manufactured policy counterexample is a separate filtered-projection operator input and is labeled accordingly.

## Commands

```bash
python3 scripts/validate_inputs.py
python3 scripts/convert_precision.py --bundled
python3 scripts/convert_precision.py --input data/generated/ellipse_head_256_360.npz --output output/input_fp32.npz --precision fp32
```

The converter reports the error caused by narrowing the stored data. It cannot restore discarded FP64 bits when converting an FP32 file back to FP64.
''')
    print("Generated README, methodology, complete results, reproducibility and previous-work documentation.")


if __name__=="__main__":main()
