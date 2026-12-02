# Results

The current result set is under `results/final/`. Earlier files directly under `results/` belong to the November 18 feasibility study and are not combined with the current benchmark.

## CPU precision and threading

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

At 512 x 512, the combined FP32/thread benefit is 4.46x over serial FP64. The precision-only serial comparison is 1.10x; FP32 threading alone is 4.04x. All numerical errors compare with serial FP64 using the same input. These are medians, not best-case runs.

| Precision | Sinogram + filtered projections + image | Output dtype |
| --- | --- | --- |
| fp64 | 6,284,672 bytes (5.99 MiB) | float64 |
| fp32 | 3,142,336 bytes (3.00 MiB) | float32 |

Array counts are not peak RSS; FFT workspace and shared source/ground-truth data are excluded. See `cpu_summary.csv` for all sizes and thread counts, and `cpu_raw.csv` for every measured call.

## Sampled precision and the cost gate

Uniform baselines were timed on every phantom with the same image width and thread request as the policies. All eight configurations (two baselines and six policy/tolerance settings) were shuffled together within each repetition. These baseline measurements belong to the policy experiment; the separate CPU scaling experiment was collected at a different time.

| Phantom | Uniform mode | Actual threads | Median FBP | IQR | Max error vs FP64 |
| --- | --- | --- | --- | --- | --- |
| head | fp64 | 4 | 79.69 ms | 74.75-80.58 ms | 0.00e+00 |
| head | fp32 | 4 | 80.23 ms | 79.67-81.12 ms | 5.72e-06 |
| random_17 | fp64 | 4 | 95.67 ms | 89.56-95.90 ms | 0.00e+00 |
| random_17 | fp32 | 4 | 92.10 ms | 84.35-92.18 ms | 1.02e-06 |
| random_29 | fp64 | 4 | 98.74 ms | 91.96-109.98 ms | 0.00e+00 |
| random_29 | fp32 | 4 | 80.02 ms | 78.61-87.04 ms | 1.20e-06 |
| random_41 | fp64 | 4 | 95.99 ms | 90.71-108.88 ms | 0.00e+00 |
| random_41 | fp32 | 4 | 79.21 ms | 76.08-79.97 ms | 9.35e-07 |

| Phantom | Policy | Tolerance | Median FBP | Speedup vs matched FP64 | Max error, worst run | Violating pixels | FP64 fallback runs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| head | sampled | 1e-05 | 124.57 ms | 0.64x | 5.37e-06 | 0 | 0/5 |
| head | sampled | 1e-06 | 130.89 ms | 0.61x | 3.64e-07 | 0 | 0/5 |
| head | sampled | 1e-07 | 127.42 ms | 0.63x | 0.00e+00 | 0 | 0/5 |
| head | auto | 1e-05 | 130.69 ms | 0.61x | 5.37e-06 | 0 | 3/5 |
| head | auto | 1e-06 | 103.91 ms | 0.77x | 0.00e+00 | 0 | 5/5 |
| head | auto | 1e-07 | 99.93 ms | 0.80x | 0.00e+00 | 0 | 5/5 |
| random_17 | sampled | 1e-05 | 104.10 ms | 0.92x | 1.07e-06 | 0 | 0/5 |
| random_17 | sampled | 1e-06 | 132.85 ms | 0.72x | 4.62e-07 | 0 | 0/5 |
| random_17 | sampled | 1e-07 | 134.62 ms | 0.71x | 0.00e+00 | 0 | 0/5 |
| random_17 | auto | 1e-05 | 93.84 ms | 1.02x | 1.07e-06 | 0 | 0/5 |
| random_17 | auto | 1e-06 | 106.26 ms | 0.90x | 0.00e+00 | 0 | 5/5 |
| random_17 | auto | 1e-07 | 98.29 ms | 0.97x | 0.00e+00 | 0 | 5/5 |
| random_29 | sampled | 1e-05 | 104.37 ms | 0.95x | 1.27e-06 | 0 | 0/5 |
| random_29 | sampled | 1e-06 | 147.70 ms | 0.67x | 4.65e-07 | 0 | 0/5 |
| random_29 | sampled | 1e-07 | 129.46 ms | 0.76x | 0.00e+00 | 0 | 0/5 |
| random_29 | auto | 1e-05 | 100.63 ms | 0.98x | 1.27e-06 | 0 | 2/5 |
| random_29 | auto | 1e-06 | 97.42 ms | 1.01x | 0.00e+00 | 0 | 5/5 |
| random_29 | auto | 1e-07 | 99.37 ms | 0.99x | 0.00e+00 | 0 | 5/5 |
| random_41 | sampled | 1e-05 | 103.42 ms | 0.93x | 9.46e-07 | 0 | 0/5 |
| random_41 | sampled | 1e-06 | 151.38 ms | 0.63x | 3.45e-07 | 0 | 0/5 |
| random_41 | sampled | 1e-07 | 149.29 ms | 0.64x | 0.00e+00 | 0 | 0/5 |
| random_41 | auto | 1e-05 | 84.10 ms | 1.14x | 9.46e-07 | 0 | 0/5 |
| random_41 | auto | 1e-06 | 104.64 ms | 0.92x | 0.00e+00 | 0 | 5/5 |
| random_41 | auto | 1e-07 | 100.16 ms | 0.96x | 0.00e+00 | 0 | 5/5 |

Speedup below 1 means the policy was slower than its matched uniform FP64 baseline. Uniform FP32 is an admissible accuracy baseline only when its observed numerical error meets the requested tolerance. Speedups versus both uniform precisions are retained in `adaptive_summary.csv`.

The head phantom is the development example. Seeds 17, 29 and 41 define separate fixed random ellipse phantoms; their exact ellipse parameters are saved in environment.json. The fixed safety factor was not fitted to those test phantoms. Repeated calls provide timing observations, not independent statistical samples of clinical cases.

The recorded phantom cases met their requested numerical tolerances. Tight targets caused widespread refinement, and the timing gate often selected FP64. Some routes changed across repetitions because estimates use measured probe times. These results do not establish a universal acceleration.

An independent manufactured operator case defeats sentinel sampling: zero sampled error, 2.491e-06 full-image error, 35 violating pixels at tolerance 1e-6. It is recorded explicitly rather than treated as a successful certification.

## MPI

| Precision | Ranks | Native broadcast + compute + gather | Helper including startup and files |
| --- | --- | --- | --- |
| fp64 | 1 | 438.93 ms | 685.70 ms |
| fp64 | 2 | 237.24 ms | 490.31 ms |
| fp64 | 4 | 122.40 ms | 377.11 ms |
| fp32 | 1 | 416.67 ms | 656.36 ms |
| fp32 | 2 | 204.96 ms | 451.13 ms |
| fp32 | 4 | 121.80 ms | 371.87 ms |

All measured MPI images match their same-precision serial images exactly. The native timing excludes file I/O and startup; the helper timing includes both. Raw calls are in `mpi_raw.csv`.

## CUDA

CUDA measurements are recorded for Tesla T4. The benchmark validates output before collecting warm event and transfer-inclusive wall times. Context creation and JIT compilation are excluded. The result was recovered from a user-provided Google Colab console capture. All six recorded source hashes match this repository.

| Mode | Warm total median | IQR | Speedup vs GPU FP64 | Max error vs CPU FP64 |
| --- | --- | --- | --- | --- |
| fp64 | 23.08 ms | 22.88-23.12 ms | 1.00x | 1.87e-14 |
| fp32 | 3.54 ms | 3.48-3.69 ms | 6.51x | 2.18e-05 |
| kahan32 | 3.57 ms | 3.46-3.87 ms | 6.46x | 2.18e-05 |
| mixed | 4.73 ms | 4.70-4.87 ms | 4.88x | 2.18e-05 |
| sampled | 25.69 ms | 25.62-39.99 ms | 0.90x | 7.84e-07 |
| auto | 24.80 ms | 24.79-38.60 ms | 0.93x | 1.87e-14 |

The separate Colab Tesla T4 run reports 34 passed and 1 MPI test skipped. Both CUDA hardware tests passed. These are separate hosts, not a single combined test-suite run.

The GPU table compares precisions on the same device. The CPU/MPI table comes from another host, so their timing ratios are not reported as CPU/GPU speedups. See [COLAB_GPU_RESULTS.md](COLAB_GPU_RESULTS.md).

## Execution conditions

- CPU: Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz.
- Compiler: g++ (Debian 14.2.0-19) 14.2.0.
- NumPy 2.3.5 and SciPy 1.17.0.
- 9 logical CPUs were visible; no exclusive-core allocation or CPU quota was established.
- 300 CPU calls, 120 policy calls, 40 matched baseline calls, 36 MPI calls.
- Five repetitions per CPU/policy setting and three per MPI setting.
- Local CPU/MPI tests: 33 passed and 2 CUDA-dependent tests skipped.
- Separate GPU evidence: 30 measured calls. The separate Colab Tesla T4 run reports 34 passed and 1 MPI test skipped. Both CUDA hardware tests passed. These are separate hosts, not a single combined test-suite run.

Median and interquartile range summarize the CPU measurements. Shared-host interference, short probe timings and scheduling variation limit transferability. The phantom and numerical results are reproducible; hardware timing values are machine-dependent.
